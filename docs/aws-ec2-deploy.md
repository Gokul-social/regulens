# Deploying ReguLens to an AWS free-tier EC2 instance

Single instance running both the API container and Postgres+pgvector — no
RDS, no load balancer, no cost beyond the free tier's 750 instance-hours/
month for 12 months. Trade-off you already accepted: a t2.micro/t3.micro
has only 1GB RAM, which is tight once the reranker (sentence-transformers
+ torch) and Postgres are both loaded. The swap file set up below turns a
memory spike into "requests get slow" instead of "the container gets
OOM-killed" — it doesn't add real capacity, so if you're seeing frequent
swapping under load, the fix is a bigger instance (t3.small, 2GB, ~$15/mo,
not free-tier), not more swap.

## 1. Launch the instance

In the EC2 console → **Launch instance**:

- **AMI:** Amazon Linux 2023 (this guide's `deploy/ec2-user-data.sh` targets it — `dnf`, not `apt`).
- **Instance type:** whichever the console marks **"Free tier eligible"** — usually `t2.micro` or `t3.micro` depending on your account's age/region.
- **Key pair:** create or select one you have the private key for (you'll need it to SSH in).
- **Network settings → Security group:** allow inbound
  - SSH (22) from **My IP** (not `0.0.0.0/0` — no reason to expose SSH to the whole internet)
  - Custom TCP (8080) from **My IP** only, and close it entirely once Nginx/TLS (see "P1: bot and alerts") is in place. Never leave 8080 open to Anywhere: it is plain HTTP.
  - For the Telegram bot (see "P1: bot and alerts"): HTTP (80) and HTTPS (443) from **Anywhere**
- **Storage:** the default (usually 8–30GB gp3) is fine; free tier covers up to 30GB.
- **Advanced details → User data:** paste the contents of [`deploy/ec2-user-data.sh`](../deploy/ec2-user-data.sh) verbatim. This runs automatically on first boot — installs Docker, the Compose and Buildx plugins, and a 2GB swap file. Takes 1-2 minutes after the instance shows "running."

Launch it, then note its **public IPv4 address**.

**Verify the security group actually saved both rules before doing anything
else** — this is the single most common snag: the launch wizard's rule form
can silently not persist a rule if you don't explicitly confirm it. Instance
page → **Security** tab → click the security group name → **Inbound rules**
tab → confirm you see a row for each rule you added: port 22 and port 8080,
plus ports 80 and 443 if you are deploying the Telegram bot behind HTTPS (see
"P1: bot and alerts"). If you are missing one (or the port-22 row's source is a specific IP address
rather than "My IP" and your IP has since changed — home/mobile IPs
routinely change), click **Edit inbound rules**, fix it, and click **Save
rules**. Skipping this check means discovering it later as `ssh`/`curl`
hanging with "Operation timed out" instead of a clear error.

## 2. Get the code and secrets onto the instance

From your own machine (adjust the key path and IP):

```bash
scp -i /path/to/your-key.pem -r \
  Dockerfile entrypoint.sh docker-compose.prod.yml requirements.txt scripts src \
  ec2-user@<PUBLIC_IP>:~/regulens/
```

(If you've pushed this repo somewhere with a remote, `git clone` on the
instance instead — simpler to keep updating later.)

SSH in and create the real `.env` (never commit this — it only needs to
exist on this instance's disk):

```bash
ssh -i /path/to/your-key.pem ec2-user@<PUBLIC_IP>
cd ~/regulens
cat > .env <<'EOF'
POSTGRES_PASSWORD=<pick a real password, not "regulens">
GOOGLE_API_KEY=<your key from https://aistudio.google.com/apikey>
EOF
```

`docker-compose.prod.yml` reads `POSTGRES_PASSWORD` and `GOOGLE_API_KEY`
(plus the P1 variables listed in the next section) from this file
automatically (`docker compose` loads `.env` from the current directory by
default) and refuses to start with a clear error if any is missing — see the `${VAR:?...}` guards in the compose file.

Optional: `CHAT_MODEL` and `CHAT_FALLBACK_MODELS` (comma-separated, tried in order when the chat model returns 503/429) can go in `.env` too. The free tier allows `gemini-4-hydrogen` (5 requests per minute); Neon, Carbon and Argon need billing enabled.

## 3. Build and start

```bash
cd ~/regulens
# Create the law-data folder as ec2-user BEFORE the first `up`: the container
# runs as root, so a folder it creates itself would be root-owned and the
# host-side copy steps in sections 5 and P2 would fail.
mkdir -p law-data/raw/pdf law-data/india
docker compose -f docker-compose.prod.yml up -d --build
```

First run builds the image (pip install + reranker model pre-download —
several minutes, same as any build of this Dockerfile) and starts both
containers. `restart: unless-stopped` means they come back automatically
after a container crash or an instance reboot (as long as the Docker
daemon itself is enabled, which the user-data script already did via
`systemctl enable --now docker`).

## 4. Verify

```bash
curl -s localhost:8080/health | python3 -m json.tool   # on the instance
```

From your own machine: `curl -s http://<PUBLIC_IP>:8080/health` (health only; this works while 8080 is open to My IP)

Expect `{"status": "ok", "database": true, "embeddings": true}` once a
real `GOOGLE_API_KEY` is set. If `embeddings` is `false`, check
`docker logs regulens-api` for the warning `_build_real_dependencies`
logs when a client fails to construct (see `src/api/main.py`) — the app
stays up and reports this gracefully rather than crashing, per the fix
made during this project's final review.

## 5. Ingest the corpus

The `/query` endpoint and the Telegram bot answer from a corpus of Indian
compliance sources (GST, labour law, and so on). Until it is loaded the table
is empty and answers say the regulatory context is missing. The compliance
calendar and Telegram bot below do not depend on it.

The api container mounts the host folder `~/regulens/law-data` at `/app/data`
(see `docker-compose.prod.yml`), so fetched and imported law text survives
rebuilds. It was created as `ec2-user` in section 3. If it is already
root-owned (the container created it), recover with
`sudo chown -R ec2-user:ec2-user ~/regulens/law-data`.
This is deliberately not the repo's `./data`, which holds only a SAMPLE
placeholder that the indexer ignores. The commands in the P2 section below
write into this folder.

Note: do not point an uptime monitor at `/health`; each call spends one
embedding request from the shared free-tier quota. `/query` is an admin/dev
endpoint (Bearer `ADMIN_TOKEN`); owners use the Telegram bot.

To run the indexer by hand (after the P2 fetch/import steps):

```bash
docker compose -f docker-compose.prod.yml exec api \
  python -m src.indexing.indexer --data-dir data
```

If it logs `No legal documents found`, `law-data/india/` is empty: fetch or
import the laws first.

Re-running on unchanged files skips chunks already saved. The content hash
includes each chunk's `source_url`, so if a source URL embeds a date and
you re-scrape, the same text gets a new hash and is inserted again; empty
the table first (`TRUNCATE documents;`) before ingesting such a re-scrape.

## 6. Updating later

```bash
# after scp'ing/pulling new code:
docker compose -f docker-compose.prod.yml up -d --build
```

Compose only rebuilds/restarts what changed; Postgres's data volume
(`regulens_pg_data`) persists across this.

## P1: bot and alerts

P1 adds the compliance calendar, a Telegram bot (`/start`, `/due`,
`/help`) and a daily alert job.

**HTTPS is required.** Telegram only delivers webhooks to an `https://`
URL on a hostname you control, so put Nginx with a Let's Encrypt
certificate in front of port 8080, as described in
the usual Nginx reverse-proxy setup. Open inbound 80 and 443 in the security
group for that.

**Admin API, web admin (`/ui`) and `/docs`.** Reach them only at
`https://<host>/ui` or `https://<host>/docs` (through Nginx/TLS) or over an SSH
tunnel (`ssh -L 8080:localhost:8080 ec2-user@<ip>`, then
`http://localhost:8080/ui`). Never browse to `http://<ip>:8080`: the
`ADMIN_TOKEN` would travel in clear text. Once Nginx is in place, restrict
port 8080 in the security group to My IP or close it.

**Existing EC2 box with the old US corpus?** The US corpus was removed from
the India deploy. One time, drop the old chunks:

```bash
docker exec regulens-postgres psql -U regulens -d regulens -c 'TRUNCATE documents;'
```


**Environment variables.** Add these to the instance's `.env` (compose
refuses to start without them):

```bash
ADMIN_TOKEN=<long random string; Bearer token for /admin/*>
TELEGRAM_BOT_TOKEN=<token from @BotFather>
TELEGRAM_WEBHOOK_SECRET=<random string, 1-256 chars of A-Z a-z 0-9 _ - only; Telegram sends it back in a header>
ASK_DAILY_LIMIT=20   # optional: questions per user per day
```

Then `docker compose -f docker-compose.prod.yml up -d --build`. The
container's `entrypoint.sh` creates or updates the app tables before
starting the API.

**Register the webhook** (once, and again if the host or secret changes):

```bash
docker exec regulens-api python -m src.bot.set_webhook --base-url https://<host>
```

It calls `setWebhook` with `<base-url>/telegram/webhook` and the secret as
Telegram's `secret_token` (the secret is never in the URL, so it stays out of
access logs), then prints `getWebhookInfo`. Check that `pending_update_count`
is small and there is no `last_error_message`.

**Daily alerts.** Install the cron file (02:30 UTC is 08:00 IST):

```bash
sudo cp deploy/regulens-alerts.cron /etc/cron.d/regulens-alerts
sudo chmod 644 /etc/cron.d/regulens-alerts
sudo systemctl enable --now crond   # Amazon Linux 2023 may not run cron by default
```

(On Amazon Linux 2023 you may first need `sudo dnf install -y cronie`.)
Output goes to `/var/log/regulens-alerts.log`. To test it now, run
`docker exec regulens-api python -m src.compliance.alerts`.

**Real business data stays on the server.** Enter the real business, its
workers and its linking details through the admin API
(`Authorization: Bearer $ADMIN_TOKEN`, see `/docs`) on the server only.
Never put them in git, in `.env.example`, or in seed files: the repo is
public and its only business is the synthetic "Demo Fabricators".

## P2: loading the law corpus on the server

Run the loaders inside the API container (`regulens-api`). Generated law text is
git-ignored, so it lives on the server only.

```bash
# fetch India Code laws (add --only cgst-2017 for one law)
docker exec regulens-api python -m src.legal.india_code

# PDFs: download them from India, copy them into ~/regulens/law-data/raw/pdf/ on the host, then
# ALWAYS dry-run first (writes nothing, prints one row per section + the TOC coverage line)
docker exec regulens-api python -m src.legal.pdf_import --key it-act-2025 \
  --pdf data/raw/pdf/it-act-2025.pdf --source-url <official URL> --dry-run
# compare the table against the PDF; only if it matches, run the real import
docker exec regulens-api python -m src.legal.pdf_import --key it-act-2025 \
  --pdf data/raw/pdf/it-act-2025.pdf --source-url <official URL>

# embed under the free tier (~1,000/day); resumable, re-run daily
docker exec regulens-api python -m src.indexing.indexer --data-dir data --only cgst-2017 --max-new 900
```

`--dry-run` is the mandatory first step for every PDF. Check the printed table
against the PDF: the first and last sections, a few headings in between, and
every number shown as `missing` (the dry run lists all of them) or `not in TOC`.
The last line, `TOC text discarded: C chars; imported body text: X chars`, is a
warning sign when C is far larger than X: the Act was probably read as table of
contents (for example, a Schedule imported in place of the Act).

`--allow-missing 4,5A,12` overrides two refusals. Use it only after checking the
PDF itself:

- Sections genuinely absent from the PDF. The importer refuses a PDF if the
  sections it found don't match its table of contents. If the PDF really does
  leave those sections out, list them.
- Numbered lines before the first section, in a PDF without a table of contents.
  The importer refuses these because a section heading may have wrapped onto the
  next line and lost its text. If those lines are not sections of the law (for
  example, a numbered list on the cover page), list their numbers.

Optional: run the indexer daily from cron until the corpus is fully loaded
(commented out; enable it only if you want it):

```
# 30 3 * * * root docker exec regulens-api python -m src.indexing.indexer --data-dir data --max-new 900 >> /var/log/regulens-index.log 2>&1
```

The container's `/app/data` is the host folder `~/regulens/law-data`, so fetched
and imported files persist across rebuilds (indexed chunks live in Postgres).
Copy PDFs straight into the host folder, no `docker cp` needed:
`cp it-act-2025.pdf ~/regulens/law-data/raw/pdf/`
(the container sees it as `data/raw/pdf/it-act-2025.pdf`).

If India Code is unreachable from EC2, fetch and import on your laptop (from
India), then copy the result over:
`scp -i /path/to/your-key.pem -r data/india/indiacode data/india/pdf ec2-user@<PUBLIC_IP>:~/regulens/law-data/india/`
and run only the indexer on the instance. Do not copy `data/india/sample/` (or `data/raw`).

Optionally set `ASK_DAILY_LIMIT` in `.env` (default 20 questions per user
per day; the compose file passes it to the container).

## If you hit an OOM kill

```bash
sudo dmesg | grep -i "out of memory\|oom"
free -h   # confirm swap is actually active (should show ~2GB under Swap)
```

If it's happening under normal single-user testing (not concurrent load),
something's off beyond just "1GB is tight" — check `docker stats` while
making a request to see which container is actually spiking. If it's
happening under real concurrent traffic, that's the free-tier ceiling
this setup accepted; move to `t3.small` (edit the instance type in the
EC2 console, requires a stop/start) rather than adding more swap.

## Cost reality check

- Free for 12 months from account creation: 750 hrs/month of `t2.micro`/`t3.micro` (one instance running 24/7 fits exactly), 30GB EBS, 100GB outbound data transfer.
- After 12 months, or if you exceed those: `t3.micro` is roughly $7-8/month on-demand, EBS storage a few cents/GB/month.
- The Gemini API itself has its own separate pricing/quota — nothing about this AWS setup changes that.

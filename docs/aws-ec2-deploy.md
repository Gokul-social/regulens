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
  - Custom TCP (8080) from **Anywhere** (or your own IP if you don't need public access yet)
- **Storage:** the default (usually 8–30GB gp3) is fine; free tier covers up to 30GB.
- **Advanced details → User data:** paste the contents of [`deploy/ec2-user-data.sh`](../deploy/ec2-user-data.sh) verbatim. This runs automatically on first boot — installs Docker, the Compose and Buildx plugins, and a 2GB swap file. Takes 1-2 minutes after the instance shows "running."

Launch it, then note its **public IPv4 address**.

**Verify the security group actually saved both rules before doing anything
else** — this is the single most common snag: the launch wizard's rule form
can silently not persist a rule if you don't explicitly confirm it. Instance
page → **Security** tab → click the security group name → **Inbound rules**
tab → confirm you see two rows, one for port 22 and one for port 8080. If
you only see one (or the port-22 row's source is a specific IP address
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
from this file automatically (`docker compose` loads `.env` from the
current directory by default) and refuses to start with a clear error if
either is missing — see the `${VAR:?...}` guards in the compose file.

## 3. Build and start

```bash
cd ~/regulens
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

From your own machine: `curl -s http://<PUBLIC_IP>:8080/health`

Expect `{"status": "ok", "database": true, "embeddings": true}` once a
real `GOOGLE_API_KEY` is set. If `embeddings` is `false`, check
`docker logs regulens-api` for the warning `_build_real_dependencies`
logs when a client fails to construct (see `src/api/main.py`) — the app
stays up and reports this gracefully rather than crashing, per the fix
made during this project's final review.

## 5. Ingest the corpus (one-time, or after a re-scrape)

Run the indexer against the running Postgres, from the instance:

```bash
docker compose -f docker-compose.prod.yml exec api \
  python -m src.indexing.indexer --data-dir data
```

(Only if you also copied `data/` onto the instance — it's not in the
`scp` list above since it's large; add `data/` to the `scp`/`git clone`
if you want to ingest here rather than pointing `DATABASE_URL` at this
box's Postgres from elsewhere.)

**Known limitation, not yet fixed:** re-running the indexer after a
future eCFR re-scrape inserts duplicate rows for unchanged regulation text
instead of skipping it. Each chunk's content hash includes its
`source_url`, and eCFR URLs contain the scrape date
(`.../on/2026-09-23/...`), so a new scrape date gives the same text a new
hash. Re-running on the *same* scrape is fine (already-saved chunks are
skipped). Before ingesting a *new* scrape, either empty the table first
(`TRUNCATE documents;`) or remove `"source_url"` from the key fields in
`compute_content_hash` (`src/indexing/indexer.py`). That is safe because
`part`, `section_id`, and `citation` already identify an eCFR chunk
without the date.

## 6. Updating later

```bash
# after scp'ing/pulling new code:
docker compose -f docker-compose.prod.yml up -d --build
```

Compose only rebuilds/restarts what changed; Postgres's data volume
(`regulens_pg_data`) persists across this.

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

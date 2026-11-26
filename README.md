# ReguLens

A retrieval-augmented (RAG) question-answering service for compliance, being rebuilt for Indian MSMEs. It cites the exact section each answer comes from.

**Sources:** Indian law (in progress, see plan).

If the retrieved text doesn't answer a question, the service says the regulatory context is missing instead of answering from general knowledge.

## How it works

**Loading data (once):** the source documents are split into chunks of about 3,000 characters on paragraph and sentence boundaries. Each chunk is embedded with Gemini (`gemini-embedding-001`, 768 dimensions) and stored in PostgreSQL.

**Answering a question:**

1. Embed the question.
2. Search two ways: vector similarity (pgvector, cosine distance, HNSW index) and keyword full-text search (`websearch_to_tsquery` + `ts_rank_cd`), top 20 each.
3. Merge the two lists with Reciprocal Rank Fusion (`1 / (60 + rank)`), keeping the top 15.
4. Keep the top 5 in fused order. (A local cross-encoder, `BAAI/bge-reranker-base`, can re-score them with `RERANK_ENABLED=true`. It is off by default: on the 52-question realistic benchmark, plain hybrid scored hit@5 1.000 / MRR 0.937, against 0.942 / 0.746 with the reranker; see [`docs/benchmark-results.md`](docs/benchmark-results.md).)
5. Ask Gemini (`gemini-3.8-flash`) to answer from only those 5 passages, citing sections.

## P1: compliance calendar and Telegram bot

On top of the Q&A service, P1 tracks a business's compliance obligations and tells the owner what is due:

- **Compliance calendar:** due dates are computed in tested code from rule rows (each with an effective date range, confidence and source URL). "Today" always means Asia/Kolkata.
- **Telegram bot:** `/start <code>` links a chat to a business, `/due` lists upcoming obligations, `/help` shows the commands. Every reply ends with "Confirm with your CA."
- **Daily alerts:** `python -m src.compliance.alerts` sends a message to linked users when something is due within 7 days. In production it runs from cron at 08:00 IST.
- **Admin API:** `/admin/*`, protected by a Bearer `ADMIN_TOKEN`, for entering business data.

Owner data never goes to the LLM, and the system only messages linked owners, never clients, workers or government. The only business in the repo is the synthetic "Demo Fabricators".

### Run the bot locally

1. Set `ADMIN_TOKEN` and `TELEGRAM_BOT_TOKEN` (from @BotFather) in `.env`, and start Postgres (`docker compose up -d`).
2. Create the tables and seed the demo business: `.venv311/bin/python scripts/seed_demo_business.py` (it ensures the schema first).
3. Start the API, open `http://localhost:8080/docs`, authorize with `ADMIN_TOKEN`, and call `POST /admin/users/{user_id}/link-code` for the demo owner to get a link code.
4. Run `.venv311/bin/python -m src.bot.poll`, then send `/start <code>` to your bot, followed by `/due`.

Production uses a webhook instead of polling; see the deployment guide.

## Web admin

Open `/ui` (for example `http://localhost:8080/ui`) and sign in with `ADMIN_TOKEN`. From there you can:
- create and edit business profiles;
- add people and issue Telegram link codes (they send `/start CODE` to the bot);
- see upcoming due dates;
- track client bills and MSMED late-payment interest (Receivables tab);
- check an invoice's GST rate (GST check tab);
- build the monthly compliance pack from a wage sheet (Compliance pack tab);
- try a law question against `/query`.

The page is plain HTML and JS with no build step, served from `src/web/`. It holds no data of its own: every call goes to the token-protected `/admin` and `/query` APIs. The token is kept in the browser tab only (sessionStorage).

## P3: Track receivables (MSMED late-payment interest)

Delayed client payments are the biggest money leak for a small contractor, so P3 tracks every bill and the interest the law lets the owner claim.

- **The law, as code** (`src/receivables/msmed.py`, checked against the Act text in the corpus):
  - **Due date (s.15):** the buyer pays within the period agreed in writing, never more than 45 days from acceptance of the work. With no written agreement, the limit is 15 days.
  - **Interest (s.16):** a late payment carries compound interest with monthly rests at 3 × the RBI Bank Rate, from the day after the due date.
  - **Part months:** the law doesn't say how to handle them, so a part month is pro-rated by its days.
  - **Rate changes:** each monthly rest uses the Bank Rate in force on the day that month starts.
- **Bank Rate as data:** `src/receivables/rules/bank_rate_in.json` holds dated rows marked `secondary_only` until checked against the RBI circular. Add a row after each RBI policy meeting.
- **Admin:** in the web admin's Receivables tab you can:
  - add bills, or import them from a CSV saved from Excel (all rows or none);
  - mark bills paid;
  - see totals per client;
  - open a draft reminder letter that cites s.15 and s.16, for the owner to review and send.
- **Bot:** `/overdue` lists overdue bills by client, and `/interest <client>` shows the interest per bill, including bills that were paid late.
- **No LLM:** both commands are fixed calculations, and owner money data never goes to the LLM.

`scripts/seed_demo_business.py` adds demo invoices dated relative to today, so overdue, due, paid-late and capped-term bills always show. All clients are fictional. A sample import file is in `data/india/sample/invoices_sample.csv`.

## P4: GST invoice checker

`src/gstcheck/` checks that an invoice carries the right GST rate.
- **Rates as data:** dated rows per type of work (`rules/gst_service_rates_in.json`):
  - job work (SAC 9988) went from 12% to 18% on 22 Sep 2025;
  - manpower supply (9985) is 18%;
  - works contracts (9954) are 18%;
  - government works contracts are marked `conflicting`, because sources disagree on when that rate changed.
- **Rate changes:** when a rate changes between the work, the invoice and the payment, CGST s.14 decides. Its six cases reduce to one rule: the rate in force on at least two of the three dates applies. An unpaid invoice assumes payment after today.
- **What it flags:**
  - GST short-charged or over-charged, with the rupee difference;
  - a SAC outside the expected heading;
  - a GST amount that doesn't match the rate;
  - for a GST-inclusive PO priced before a rate rise, the margin lost.
- **Where it runs:** stateless API (`POST /admin/gst-check`), the GST check tab, and bot `/gstrate`.

## P5: Monthly compliance pack

`src/payroll/` turns a wage sheet (CSV) into what principal employers ask for before releasing a bill.
- **Wage sheet:** gross pay, with overtime at 2× (daily wage ÷ 8 per hour) and the Code on Wages 50% rule for PF wages.
- **EPF and ESI:**
  - EPF is 12% + 12%, with the employer share split into 8.33% EPS and the rest to EPF. The ceiling is ₹15,000, or ₹25,000 from 17 Sep 2026.
  - ESI is 0.75% + 3.25% on gross wages up to ₹21,000.
- **EPFO ECR text file:** 11 `#~#`-separated fields, in whole rupees.
- **Wage register CSV,** with cells escaped so Excel can't run formulas from them.
- **Checks:**
  - the TN minimum wage (general engineering and fabrication, ₹402.08 a day from 1 Apr 2026);
  - missing UAN or ESIC numbers;
  - the PF cost jump after the ceiling rise;
  - names against the muster roll (optional CSV).
- **Due dates:** wages by the 7th, PF and ESI by the 15th.
- **Refused month:** September 2026 is a split month where sources disagree, so the pack refuses to compute it.
- **Privacy:** worker data is processed in memory and returned. Nothing is stored or logged.
- **Sources:** parameters live in `rules/labour_params_in.json`, each with its source and confidence (secondary until checked against the Gazette or EPFO). EPFO admin and EDLI charges are not included; the portal adds them. Sample files: `data/india/sample/wages_sample.csv` and `muster_sample.csv`.

## P2: Ask (Indian law corpus)

Linked users can type a law question in Telegram and get an answer with citations and effective dates. In the bot, each source whose manifest `confidence` is not `verified_primary` is flagged: ` (secondary source, verify)` for `secondary_only`, and ` ⚠️ (sources disagree, confirm)` for `conflicting`. The `/query` model context uses the markers `[UNVERIFIED]`, `[DRAFT]` and `[SOURCES DISAGREE]`.

**Privacy.** Before anything reaches the LLM the question is scrubbed (GSTIN, PAN, Udyam numbers, phone numbers, Aadhaar-like IDs, email, IFSC, account numbers, and the business's known names). No question text is stored. `/query` scrubs too and is an admin/dev endpoint (Bearer `ADMIN_TOKEN`; owners use the bot). Each linked user is limited to `ASK_DAILY_LIMIT` questions per day (default 20).

**Load the corpus.** The manifest `src/legal/manifest.json` lists every law. Every entry starts as `confidence: secondary_only`.

1. Fetch the India Code laws (cgst-2017, msmed-2006, code-wages-2019, ir-code-2020, ss-code-2020, osh-code-2020) into `data/india/indiacode/`:
   `python -m src.legal.india_code` (or `--only cgst-2017`; the cache is `data/raw/indiacode/`).
2. For manifest rows with source `pdf` (it-act-2025, it-rules-2026, labour-central-rules-2026, tn-labour-draft-rules-2022, epf-ceiling-2026, it-act-1961), download each official PDF yourself to `data/raw/pdf/`. For every PDF, the first step is always a dry run:
   `python -m src.legal.pdf_import --key it-act-2025 --pdf data/raw/pdf/it-act-2025.pdf --source-url <official URL> --dry-run`
   It runs every check, writes nothing, and prints one row per section (number, heading, body length, first 60 characters), a `TOC numbers: N, imported: M, missing: …` line that lists every missing number, and a `TOC text discarded: C chars; imported body text: X chars` line. Compare that table against the PDF (first and last sections, a few headings in between, anything listed as missing or "not in TOC"). If the discarded TOC text is far larger than the imported body text, the Act was probably read as table of contents (for example, a Schedule imported in place of the Act). Run the same command without `--dry-run` only when the table matches the PDF.
   Official sites may block non-Indian IPs, so download from India. Scanned PDFs are rejected (no OCR).
   `--allow-missing 4,5A,12` overrides two refusals. Use it only after checking the PDF itself:
   - Sections genuinely absent from the PDF. The importer refuses a PDF if the sections it found don't match its table of contents. If the PDF really does leave those sections out, list them.
   - Numbered lines before the first section, in a PDF without a table of contents. The importer refuses these because a section heading may have wrapped onto the next line and lost its text. If those lines are not sections of the law (for example, a numbered list on the cover page), list their numbers.
3. Index under the free tier (about 1,000 embeddings a day). The indexer resumes, so run it once a day:
   `python -m src.indexing.indexer --data-dir data --only cgst-2017 --max-new 900`
   The tracked placeholder in `data/india/sample/` is skipped unless you pass `--include-sample` (dev only).
4. Run the benchmark (a local/dev step; `evals/` is not in the Docker image): `python -m evals.india_benchmark --modes all` (optionally `--as-of YYYY-MM-DD`). It prints hit@5 and MRR per mode and writes `evals/india_benchmark_results.md` (git-ignored), headed with the golden file's name. `--golden PATH` picks the question set: the default `evals/india_golden.jsonl` has 12 questions phrased like section titles, and `evals/india_golden_realistic.jsonl` has 52 questions phrased the way a Tamil Nadu fabrication or labour contractor types them (30 CGST, 10 MSMED, 12 Code on Wages; 15 expect more than one section, and a hit on any of them counts). Each realistic row's `note` names the sub-section that answers it. Each mode ranks chunks, maps them to documents, drops repeats, and keeps the first 5 unique documents: `vector` is vector search alone, `keyword` is full-text alone, `hybrid` fuses both with Reciprocal Rank Fusion, and `hybrid_rerank` reranks all fused candidates before taking the first 5 unique documents.
5. Spot-check a law against the Gazette, then set its manifest `confidence` to `verified_primary`.
6. Ask from Telegram: send a question to the linked bot.

Known limitations: sections inserted by an amendment inherit the Act's `effective_from`; when a document disappears from the source, its old chunks are not cleaned up automatically (no corpus-level orphan cleanup); OCR is not supported.

## Architecture

```
client ──► FastAPI (/health, /query, /admin, /telegram) ──► Postgres + pgvector
               │   /ui web admin            (chunks, vectors, full-text index,
               │                             businesses, users, invoices)
               ▼
          Google Gemini API (embeddings + answers)
```

Both the API and Postgres run as Docker containers. `docker-compose.prod.yml` runs them together on one server.

## Project layout

| Path | What it is |
|---|---|
| `data/` | Source corpus (Indian law documents to be added) |
| `src/indexing/` | Chunker, schema, and the batch indexer (embed and store) |
| `src/retrieval/` | Hybrid search, RRF, and the optional cross-encoder reranker |
| `src/business/`, `src/compliance/`, `src/bot/` | Business data, due-date calendar and alerts, Telegram bot |
| `src/receivables/` | Invoices, MSMED due dates and interest, CSV import, reminder drafts |
| `src/gstcheck/` | GST rate per invoice (CGST s.14 on rate changes), SAC and arithmetic checks |
| `src/payroll/` | Monthly compliance pack: wage sheet, EPF/ESI, ECR file, wage register, muster check |
| `src/web/` | The web admin page (`/ui`) |
| `src/api/` | FastAPI app, request/response schemas, and the answer prompt |
| `src/common/` | Shared data types, helpers, and the embeddings client |
| `evals/` | Synthetic eval-set generator and benchmark (retrieval metrics + Ragas) |
| `tests/` | Unit tests, plus integration tests against a real Postgres |
| `deploy/`, `docs/` | AWS EC2 bootstrap script and deployment guide |
| `scripts/` | Swap-file setup, reranker pre-download, Cloud Run deploy script |

## Local setup

Requires Python 3.11 and Docker.

```bash
python3.11 -m venv .venv311
.venv311/bin/pip install -r requirements.txt -r requirements-dev.txt

cp .env.example .env          # then set GOOGLE_API_KEY (from https://aistudio.google.com/apikey)
docker compose up -d          # local Postgres + pgvector on port 5433
```

## Common tasks

```bash
# Run the tests (integration tests skip if Postgres isn't running;
# the reranker test downloads a ~280 MB model on first run)
.venv311/bin/pytest

# Load the corpus into Postgres
.venv311/bin/python -m src.indexing.indexer --data-dir data

# Start the API locally, then open http://localhost:8080/docs
.venv311/bin/uvicorn src.api.main:app --port 8080
```

### Example query

```bash
curl -s -X POST localhost:8080/query -H 'content-type: application/json' \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -d '{"question": "What is the time limit to claim input tax credit?"}'
```

Optional filter: `filter_doc_type` (matches the chunk's `doc_type`).

## Deployment

- **AWS EC2 (free tier):** step-by-step guide in [`docs/aws-ec2-deploy.md`](docs/aws-ec2-deploy.md).
- **Google Cloud Run:** `scripts/deploy_cloud_run.sh`.

## Limits worth knowing

- **Gemini free tier:** 100 embeddings per minute and 1,000 per day. Loading a large corpus on the free tier can take several days. The indexer waits when it hits the per-minute limit, stops at the daily limit, and skips already-saved chunks when re-run.
- **Answer models:** if the chat model is overloaded (503/429), each answer is retried and then handed to the next model in `CHAT_FALLBACK_MODELS` (default: flash, hydrogen, then `gemini-3.5-flash-lite`, which often still answers when the larger models report high demand). The free tier allows `gemini-4-hydrogen` (5 requests per minute); Neon, Carbon and Argon need billing enabled.
- **Memory:** the API container uses about 550–850 MB at idle, so a 1 GB server is tight. See the deployment guide.

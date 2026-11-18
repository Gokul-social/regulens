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
4. Re-score those 15 with a local cross-encoder (`BAAI/bge-reranker-base`) and keep the top 5.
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
2. Create the tables: `.venv311/bin/python -m src.db.app_schema`, then seed the demo business: `.venv311/bin/python -c "from sqlalchemy import create_engine; from src.business.demo import seed_demo_business; from src.config import get_settings; print(seed_demo_business(create_engine(get_settings().database_url)))"`.
3. Start the API, open `http://localhost:8080/docs`, authorize with `ADMIN_TOKEN`, and call `POST /admin/users/{user_id}/link-code` for the demo owner to get a link code.
4. Run `.venv311/bin/python -m src.bot.poll`, then send `/start <code>` to your bot, followed by `/due`.

Production uses a webhook instead of polling; see the deployment guide.

## Architecture

```
client ──► FastAPI (/health, /query, /admin, /telegram) ──► Postgres + pgvector
               │   (reranker runs here)     (chunks, vectors, full-text index)
               ▼
          Google Gemini API (embeddings + answers)
```

Both the API and Postgres run as Docker containers. `docker-compose.prod.yml` runs them together on one server.

## Project layout

| Path | What it is |
|---|---|
| `data/` | Source corpus (Indian law documents to be added) |
| `src/indexing/` | Chunker, schema, and the batch indexer (embed and store) |
| `src/retrieval/` | Hybrid search, RRF, and the cross-encoder reranker |
| `src/business/`, `src/compliance/`, `src/bot/` | Business data, due-date calendar and alerts, Telegram bot |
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
  -d '{"question": "What is the time limit to claim input tax credit?"}'
```

Optional filter: `filter_source` (matches the chunk's `doc_type`).

## Deployment

- **AWS EC2 (free tier):** step-by-step guide in [`docs/aws-ec2-deploy.md`](docs/aws-ec2-deploy.md).
- **Google Cloud Run:** `scripts/deploy_cloud_run.sh`.

## Limits worth knowing

- **Gemini free tier:** 100 embeddings per minute and 1,000 per day. Loading a large corpus on the free tier can take several days. The indexer waits when it hits the per-minute limit, stops at the daily limit, and skips already-saved chunks when re-run.
- **Memory:** the API container uses about 550–850 MB at idle, so a 1 GB server is tight. See the deployment guide.

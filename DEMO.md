# ReguLens demo guide

A 5–7 minute live demo, plus the talking points behind it. Everything shown uses the synthetic "Demo Fabricators" business. All client names are fictional.

## 1. Before the interview (do this once, the day before)

```bash
cd regulens
open -a Docker                      # Docker Desktop must be running
docker compose up -d                # Postgres + pgvector on port 5433
.venv311/bin/python -m src.db.app_schema          # tables (safe to re-run)
.venv311/bin/python scripts/seed_demo_business.py # demo business + 9 invoices (safe to re-run)
.venv311/bin/pytest -q              # expect all tests to pass
```

Check `.env`:
- `GOOGLE_API_KEY` is set (law answers need it).
- `ADMIN_TOKEN` is set (web admin sign-in). See it with `grep ADMIN_TOKEN .env`.
- Optional, for the Telegram part: `TELEGRAM_BOT_TOKEN` from @BotFather in Telegram (`/newbot`).

**Faster answers on demo day.** Gemini's free models sometimes return "high demand" (503). The app then retries and falls back to the next model, which works but can take about 30 s. Before the demo, try one question. If it's slow, add these two lines to `.env` and restart the API:

```
CHAT_MODEL=gemini-3.5-flash-lite
LLM_RETRY_ATTEMPTS=1
```

## 2. Start the demo (two terminals)

```bash
# Terminal 1: the API and the web admin
.venv311/bin/uvicorn src.api.main:app --port 8080

# Terminal 2 (only if you set TELEGRAM_BOT_TOKEN): the bot, by polling, no server needed
.venv311/bin/python -m src.bot.poll
```

Open http://localhost:8080/ui and sign in with `ADMIN_TOKEN`.

## 3. The demo script

**Opening line (15 s).** "My father runs a ₹2 crore labour-contracting firm in Chennai. Research showed his biggest money leak isn't tax: it's clients paying 90–120 days late, when the MSMED Act says 45. ReguLens is a compliance and money assistant for small Indian businesses like his."

1. **Profile tab (30 s).** "The business profile drives everything. Turnover, GST scheme, headcount and TDS status decide which rules apply." Point out that the turnover hint shows ₹2.5 crore in Indian units.
2. **Calendar tab (45 s).** "Due dates are computed in plain, tested code from rule rows. Each row has an effective date, a source link and a confidence level." Point to a "Secondary source" or "Conflicting" badge: "I never hide uncertainty. If two sources disagree, the owner sees it."
3. **Receivables tab (2 min, the main event).**
   - The three totals: outstanding, overdue, and interest you can claim.
   - "Section 15: a buyer must pay within the agreed term, never more than 45 days, or 15 days with no written agreement. Section 16: late payment carries compound interest with monthly rests at 3 × the RBI Bank Rate."
   - DF-106 shows *term capped at 45 days by law*: "the client agreed 90 days, but the law caps it."
   - Click **Reminder** on DF-101: "a draft letter citing s.15 and s.16 with the exact interest. It is draft-only; the owner reviews and sends it."
   - Click **Mark paid**: the totals update instantly.
   - Import `data/india/sample/invoices_sample.csv`: "owners live in Excel. Import is all or nothing." Import it again to show the duplicate being refused with nothing saved.
   - "The interest maths is pure functions with tests, never the LLM. The Bank Rate is versioned data, marked 'secondary source' until verified."
4. **Ask tab (1 min).** Ask: *My client is holding my bill for 4 months. Can I charge interest?* The answer cites MSMED s.16 and s.15 and ends with "Confirm with your CA."
   - "Hybrid retrieval: pgvector plus Postgres full-text search, merged with Reciprocal Rank Fusion."
   - "The question is scrubbed of GSTIN, PAN, phone numbers and names before it reaches Gemini."
5. **GST check tab (1 min).** Choose *Job work for a GST-registered client*. Enter: work done 10 Sep 2025, invoice 25 Sep 2025, payment blank, PO date 1 Jun 2025, ₹2,50,000 taxable, rate charged 12%.
   - The result says **Under-charged, short by ₹15,000**: "job work went from 12% to 18% on 22 Sep 2025."
   - "When the rate changes mid-job, CGST s.14 decides. Its six cases reduce to one rule: the rate in force on two of the three dates (work done, invoice, payment) applies. I turned the statute into a tested function."
   - Point to the PO warning: "on a GST-inclusive price fixed at 12%, he now keeps about 5% less before GST."
6. **Compliance pack tab (1 min).** Pick October 2026, upload `data/india/sample/wages_sample.csv` and `muster_sample.csv`, then **Build pack**.
   - "Principal employers hold my father's bills until he shows PF and ESI challans, the ECR and a wage register. This builds all of it from one sheet."
   - Point at the checks: a worker below the TN minimum wage, a missing UAN, the PF cost jump from the new ₹25,000 ceiling, and the muster-roll name mismatch.
   - Click **Download ECR**: "this is the EPFO upload format."
   - "Worker data is processed in memory and never stored. That's the privacy-law-friendly default."
7. **Telegram (1 min, if set up).** In the People tab, click **Get link code** for Demo Owner. Then in Telegram send `/start CODE`, then `/due`, `/overdue`, `/interest alpha`, `/gstrate`. "The owner never opens a web page. The money commands are fixed calculations, so no owner data ever goes to the LLM."

**Closing line.** "It's built in phases with a test-first workflow (556 tests), CI on every PR and a measured benchmark. Next: verify every rate against the Gazette and EPFO originals, then add RBI/SEBI rules and onboarding for other businesses."

## 4. Talking points (for "tell me about a decision you made")

- **Measured, then decided: dropping the reranker.**
  - I wrote a 52-question benchmark in the words an owner actually uses.
  - Plain hybrid search scored hit@5 1.000 / MRR 0.937. Adding the cross-encoder reranker *lowered* it to 0.942 / 0.746: it's English-only and reads only 512 tokens of chunks that are about 3,000 characters long.
  - So I made it optional and off by default. That also made startup faster. The recorded run is in `docs/benchmark-results.md`.
  - Be honest about the limits: keyword search added almost nothing on owner-style wording (hybrid equals vector here), and the set is small and written by me, so it's a regression check, not an accuracy claim.
- **Compute, don't generate.** Due dates, MSMED interest and totals are deterministic, tested code. The LLM only explains law, from retrieved text, with citations. If the retrieved text doesn't answer the question, it says so instead of guessing.
- **Date-versioned law.**
  - Every legal chunk has effective-from/to dates, a status and a confidence. Queries default to the law in force today and accept an "as of" date.
  - Rates like the Bank Rate are dated rows, and each monthly interest period uses the rate in force when that month started.
- **Reliability.**
  - Gemini models do return 503 under load. Answers retry with exponential backoff and jitter, then fall back across a chain of models, ending with a lite model.
  - Only transient errors are retried. A 400 surfaces immediately.
  - If everything fails, the owner gets a polite "try again" and their daily quota isn't used.
- **Privacy by design.**
  - Questions are scrubbed before they reach the LLM (GSTIN, PAN, Aadhaar-like IDs, phone numbers, bank details, known names), and no question text is stored.
  - The bot only replies to linked chats.
  - Data is multi-tenant: every owner table has a `business_id`.
- **Web security.**
  - The admin page is static: no server-side rendering of data, and a strict Content-Security-Policy with no inline scripts.
  - All data is written to the page as text, and tests fail the build if `innerHTML` appears.
  - The token lives only in the browser tab, and the users API never returns Telegram chat IDs.
- **Data integrity.** CSV import is one transaction, all rows or none. Invoice numbers are unique per business, enforced by the database.

## 5. Likely questions

- **"Why Postgres for vectors instead of a vector DB?"** One database for vectors, full-text search and business data. Hybrid search is a single SQL round trip, and the HNSW index is plenty at this corpus size (about 1,300 chunks when every loaded law is indexed). It's also simpler to run on one small EC2 box.
- **"How do you know answers are right?"** Retrieval is benchmarked (hit@5, MRR). Answers must cite retrieved sections. Unverified sources are flagged in the answer, and every answer tells the owner to confirm with a CA. Money figures come from tested code, not the model.
- **"What would you do with more time?"** Verify every law and the Bank Rate against the Gazette and RBI originals and mark them `verified_primary`. Add RBI/SEBI rules (P6; RBI blocks automated downloads, so documents would be added by hand). Track ESI contribution periods and the split EPF month. Move from Telegram to WhatsApp. Deploy on EC2 behind Nginx/TLS (the guide is in `docs/aws-ec2-deploy.md`).
- **"How does it scale to other businesses?"** Rules are data rows with conditions (turnover, headcount, state, GST scheme). A new business only needs a profile, not new code.

## 6. If something breaks live

- **Gemini busy or slow:** the app shows "The answer models are busy". Switch to the Receivables and Calendar tabs, which need no AI and no internet beyond localhost. See "Faster answers" above.
- **No Telegram token:** skip step 5 and show the same `/overdue` logic through the Receivables tab.
- **Database not running:** `open -a Docker && docker compose up -d`, then reload the page.

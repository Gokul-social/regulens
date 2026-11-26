# Answer Reliability + Realistic Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** (1) The owner rarely sees "unavailable" when a Gemini model is temporarily overloaded (503), because answers retry briefly and then fall back to other models. (2) A benchmark of about 50 questions worded the way a small-business owner actually asks, so the retrieval numbers can be defended.

**Context (2026-11-25):**
- In live use, `gemini-4-hydrogen` returned `503 UNAVAILABLE — high demand` on 2 of 3 calls, and `gemini-3.8-flash` returned the same once.
- The 12-question benchmark gave vector 1.000/1.000, keyword 0.250, hybrid 0.917/0.875, and hybrid_rerank 0.917/0.736 (hit@5/MRR). Its questions mirror section titles, so it can't support a claim.

**Spec:** `/Users/gokulsmac/Desktop/AI COMPLIANCE/docs/superpowers/specs/2026-11-10-regulens-india-design.md`.

**Branch:** `p2-reliability`, from `main` at 26d03ab.

## Global Constraints
- All P0–P2 constraints still hold:
  - No owner data goes to an LLM unscrubbed.
  - No question text is logged or stored.
  - Every rules answer ends with exactly `Confirm with your CA.`
  - No real business data appears in git.
  - Secrets are never logged.
- Retries and fallbacks never log question or answer text. A log line may name a model and an exception type only.
- Tests never call the real Gemini API. Use fakes.
- No new dependencies.

## Review Focus
1. **All models fail.** When the primary model and every fallback raise, `answer_question` still raises `AskUnavailable` and the owner gets `ASK_UNAVAILABLE_TEXT`. Nothing crashes, and the quota is not consumed.
2. **Only transient errors trigger retries and fallbacks.** These are 503/UNAVAILABLE, 429/RESOURCE_EXHAUSTED and timeouts. A 400/invalid-argument error, or a scrubbing or programming error, must surface immediately, not be retried three times.
3. **Fallback answers stay honest.** A fallback answer still ends with the CA footer and still carries sources.

---

### Task 1: Retry + model fallback for answer generation

**Files:**
- Create: `src/ask/llm.py`, `tests/unit/test_llm_fallback.py`
- Modify: `src/config.py`, `src/api/main.py` (`_build_real_dependencies`), `.env.example`, `docker-compose.prod.yml`, `README.md`, `docs/aws-ec2-deploy.md`

**Interfaces:**
- New settings in `Settings`:
  - `chat_fallback_models: str = "gemini-3.8-flash"`: comma-separated, tried in order after `chat_model`. Entries that are empty or equal to `chat_model` are ignored.
  - `llm_retry_attempts: int = 2`: attempts per model, including the first one.
  - `llm_retry_wait_s: float = 2.0`: base wait. Exponential with jitter, capped at 10 s.
- `is_transient(exc: BaseException) -> bool` in `src/ask/llm.py`:
  - True for: Google API errors whose status or message contains 503, UNAVAILABLE, 429, RESOURCE_EXHAUSTED, 500, INTERNAL or DEADLINE_EXCEEDED; httpx timeout and connect errors; `TimeoutError`.
  - False otherwise, for example 400/INVALID_ARGUMENT, PERMISSION_DENIED, `ValueError`.
  - Inspect the exception and its `__cause__` chain, because LangChain wraps the google-genai error.
- `class FallbackChat`: a minimal object exposing `invoke(messages) -> AIMessage`, so `generate_answer(llm, …)` keeps working unchanged.
  - Construction: `FallbackChat(models: list[tuple[str, BaseChatModel]], *, attempts: int, wait_s: float, sleep=time.sleep)`.
  - For each model in order, try up to `attempts` times. On a transient error, wait and retry; once a model's attempts are used up, move to the next model. A non-transient error is re-raised immediately.
  - When every model has failed, re-raise the last transient error.
  - Log at WARNING `"answer model %s unavailable (%s); trying next"` with the model name and exception type only. When a fallback model answers, log at INFO `"answered by fallback model %s"`.
- `build_chat_model(settings) -> FallbackChat` builds one `ChatGoogleGenerativeAI` per model name. It passes `max_retries=0` (or the library's equivalent) so the library's own retries don't multiply with ours.
- `_build_real_dependencies` uses `build_chat_model(settings)`. Keep its existing degrade-to-None behaviour when construction fails. `AppDependencies.llm` may hold a `FallbackChat`; annotate it as `BaseChatModel | FallbackChat | None`, or use a small Protocol with `invoke`.
- Docs and config:
  - `.env.example` gains `CHAT_FALLBACK_MODELS=gemini-3.8-flash`.
  - `docker-compose.prod.yml` passes `CHAT_FALLBACK_MODELS: ${CHAT_FALLBACK_MODELS:-gemini-3.8-flash}`.
  - README and deploy doc each get one line: the free tier allows `gemini-4-hydrogen` (5 RPM), while Neon/Carbon/Argon need billing.

- [ ] **Step 1: Write failing tests**, using fake chat models that raise or return `AIMessage`, and with `sleep` injected so tests are fast:
  - `test_primary_ok_no_fallback`
  - `test_transient_retries_then_succeeds_same_model`: 503 once, then OK. Two calls, and `sleep` is called once.
  - `test_falls_back_after_attempts_exhausted`: the primary gives 503 every time, the fallback answers, and the INFO log names the fallback model.
  - `test_non_transient_raises_immediately`: a 400 is raised after one call, and the fallback is not called.
  - `test_all_fail_raises_last_transient`
  - `test_is_transient_unwraps_cause_chain`: a LangChain-style wrapper around a 503 returns True.
  - `test_logs_contain_no_message_text`: use caplog, and check the question string is absent.
  - `test_build_chat_model_dedupes_and_orders`: `chat_model=gemini-4-hydrogen` with fallbacks `"gemini-3.8-flash, gemini-4-hydrogen,"` gives the order [hydrogen, flash]. Monkeypatch `ChatGoogleGenerativeAI` with a fake.
  - `test_answer_question_unavailable_when_all_models_fail`: goes through `answer_question` and expects `AskUnavailable`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the full suite and `ruff check .`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: retry and model fallback for answer generation`.

### Task 2: Realistic benchmark (about 50 owner-style questions)

**Files:**
- Create: `evals/india_golden_realistic.jsonl`, plus tests in `tests/unit/test_india_benchmark.py`
- Modify: `evals/india_benchmark.py` (`--golden PATH`, which defaults to the existing 12-question file), `README.md` (benchmark section)

**Requirements:**
- 48–55 rows of `{"question": str, "expected_doc_ids": [str], "note": str}`. They use only the indexed corpora `cgst-2017`, `msmed-2006` and `code-wages-2019`, and `expected_doc_ids` must exist in `data/india/indiacode/`.
- Phrasing: the everyday words of a Tamil Nadu fabrication or labour contractor, not section titles.
  - Examples: "my client L&T is holding my bill for 4 months, can I charge interest?", "do I need GST registration if my turnover is 25 lakh?", "can I take credit for GST paid on my company car?"
  - Mix short and long questions, some with typos or Indian English, and some that need two sections (list both).
  - No question may copy more than 3 consecutive words from its target section's title.
  - Use synthetic business details only: "Demo Fabricators", or no name at all.
- The implementer must open each target section's text in `data/india/indiacode/<key>/` and confirm the section really answers the question. Record a one-line justification in `note`. Never guess a doc_id from memory.
- Balance: about 30 CGST, 8–10 MSMED, 10–12 Code on Wages.
- The CLI writes results to `evals/india_benchmark_results.md` with the golden file's name in the heading.
- Tests:
  - `test_realistic_golden_valid`: 48–55 rows, every expected doc_id exists among the corpus files when they are present (skip if `data/india/indiacode` is absent, as in CI), and the "no more than 3 consecutive title words" rule holds for every row against that section's title.
  - `test_cli_golden_flag`: the parser accepts `--golden`.
- Do NOT run the live benchmark. The controller runs it after review.
- Commit `feat: realistic owner-style benchmark questions`.

# Retrieval benchmark results

**Run:** 2026-11-26, `python -m evals.india_benchmark --modes all --golden evals/india_golden_realistic.jsonl`

**Question set:** 52 questions phrased the way a Tamil Nadu fabrication or labour contractor types them (30 CGST, 10 MSMED, 12 Code on Wages). 15 of them accept more than one correct section, and a hit on any of them counts.

**Corpus indexed:** cgst-2017 (386 chunks), msmed-2006 (50), code-wages-2019 (101).

| mode | hit@5 | MRR |
|---|---|---|
| vector | 1.000 | 0.937 |
| keyword | 0.019 | 0.004 |
| hybrid (RRF) | 1.000 | 0.937 |
| hybrid + cross-encoder rerank | 0.942 | 0.746 |

**What it means**
- **The reranker hurts.** `BAAI/bge-reranker-base` is English-oriented and reads only 512 tokens of chunks that are about 3,000 characters long. So the app keeps fused order by default (`RERANK_ENABLED=false`).
- **Keyword search adds almost nothing here.** Postgres full-text search barely matches everyday wording ("holding my bill") against statute wording, so on this set hybrid equals vector. Hybrid is kept because keyword search helps with exact terms and section numbers, which this question set doesn't test.
- **Limits:** the set is small and was written by the developer, and each section was checked against the Act text. Treat the numbers as a regression check, not a general accuracy claim.

`evals/india_benchmark_results.md` is the CLI's scratch output (git-ignored). This file is the recorded result.

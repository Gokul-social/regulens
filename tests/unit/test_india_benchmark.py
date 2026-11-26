import json
import re
from datetime import date
from pathlib import Path

import pytest

from evals import india_benchmark as ib
from src.common.models import RankedResult, SearchResult


def test_hit_at_k():
    assert ib.hit_at_k(["a", "b", "c"], ["c"], k=5) == 1.0
    assert ib.hit_at_k(["a", "b", "c"], ["c"], k=2) == 0.0
    assert ib.hit_at_k([], ["c"]) == 0.0


def test_reciprocal_rank():
    assert ib.reciprocal_rank(["a", "b", "c"], ["c"]) == pytest.approx(1 / 3)
    assert ib.reciprocal_rank(["a", "b"], ["z"]) == 0.0
    assert ib.reciprocal_rank(["a", "b", "c"], ["c", "b"]) == pytest.approx(1 / 2)


def test_golden_file_valid():
    path = Path(ib.__file__).parent / "india_golden.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(rows) == 12
    for r in rows:
        assert r["question"].strip()
        assert r["expected_doc_ids"] and all(r["expected_doc_ids"])


def test_unique_doc_ids_dedupes_in_order():
    rs = [_sr("c1", "a"), _sr("c2", "a"), _sr("c3", "b")]
    assert ib.unique_doc_ids(rs) == ["a", "b"]


def _sr(id_, doc_id, rank=1):
    return SearchResult(id=id_, content="x", metadata={"doc_id": doc_id}, score=1.0, rank=rank)


class _Emb:
    def __init__(self):
        self.calls = 0

    def embed_query(self, q):
        self.calls += 1
        return [0.0]


@pytest.fixture
def fakes(monkeypatch):
    # 6 chunks, duplicate doc "a" first; expected doc "t" is the 3rd unique doc.
    chunks = [_sr("1", "a"), _sr("2", "a"), _sr("3", "b"), _sr("4", "t"), _sr("5", "c"), _sr("6", "d")]
    seen = {}

    def fake_vec(engine, emb, q, *, top_k, filters=None, as_of=None):
        emb.embed_query(q)
        seen["as_of"] = as_of
        return chunks

    def fake_kw(engine, q, *, top_k, filters=None, as_of=None):
        return chunks[::-1]

    def fake_hyb(engine, emb, q, *, top_k, top_n, filters=None, as_of=None):
        emb.embed_query(q)
        return chunks

    monkeypatch.setattr(ib, "vector_search", fake_vec)
    monkeypatch.setattr(ib, "keyword_search", fake_kw)
    monkeypatch.setattr(ib, "hybrid_search", fake_hyb)
    return seen


ROWS = [{"question": "q", "expected_doc_ids": ["t"]}]
AS_OF = date(2026, 1, 1)


def test_run_vector(fakes):
    emb = _Emb()
    out = ib.run(None, emb, None, ROWS, mode="vector", as_of=AS_OF)
    assert out == {"hit@5": 1.0, "mrr": pytest.approx(1 / 3)}
    assert emb.calls == 1 and fakes["as_of"] == AS_OF


def test_run_keyword_does_not_embed(fakes):
    emb = _Emb()
    out = ib.run(None, None, None, ROWS, mode="keyword", as_of=AS_OF)
    # reversed: d, c, t, b, a -> t is rank 3
    assert out["mrr"] == pytest.approx(1 / 3) and emb.calls == 0


def test_run_hybrid(fakes):
    out = ib.run(None, _Emb(), None, ROWS, mode="hybrid", as_of=AS_OF)
    assert out["hit@5"] == 1.0 and out["mrr"] == pytest.approx(1 / 3)


class _PromotingReranker:
    """Puts doc "t" first and records what it was asked to rerank."""

    def __init__(self):
        self.n_candidates = None
        self.top_n = None

    def rerank(self, query, candidates, *, top_n=5):
        self.n_candidates, self.top_n = len(candidates), top_n
        ordered = sorted(candidates, key=lambda c: c.metadata["doc_id"] != "t")[:top_n]
        return [
            RankedResult(id=c.id, content=c.content, metadata=c.metadata, relevance_score=1.0, citation="c")
            for c in ordered
        ]


def test_run_hybrid_rerank(fakes):
    # hybrid ranks t 3rd; the reranker promotes it to 1st, so MRR differs from hybrid.
    rr = _PromotingReranker()
    out = ib.run(None, _Emb(), rr, ROWS, mode="hybrid_rerank", as_of=AS_OF)
    assert out["mrr"] == pytest.approx(1.0)
    # all fused candidates are reranked (no truncation before de-duplication)
    assert rr.n_candidates == 6 and rr.top_n == 6


def test_run_unknown_mode():
    with pytest.raises(ValueError):
        ib.run(None, None, None, ROWS, mode="bogus", as_of=AS_OF)  # type: ignore[arg-type]


def test_parse_modes():
    assert ib.parse_modes("all") == list(ib.MODES)
    assert ib.parse_modes("vector,keyword") == ["vector", "keyword"]
    with pytest.raises(ValueError):
        ib.parse_modes("nope")


REALISTIC_PATH = Path(ib.__file__).parent / "india_golden_realistic.jsonl"
CORPUS_DIR = Path(ib.__file__).parent.parent / "data" / "india" / "indiacode"
INDEXED_CORPORA = ("cgst-2017", "msmed-2006", "code-wages-2019")


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _longest_shared_run(question: str, title: str) -> int:
    """Length of the longest run of consecutive words shared by question and title."""
    q, t = _words(question), _words(title)
    best = 0
    for i in range(len(q)):
        for j in range(len(t)):
            n = 0
            while i + n < len(q) and j + n < len(t) and q[i + n] == t[j + n]:
                n += 1
            best = max(best, n)
    return best


def test_longest_shared_run():
    assert _longest_shared_run("can I take input tax credit?", "Section 16: taking input tax credit") == 3
    assert _longest_shared_run("Time limit for payment of my wages", "Time limit for payment of wages") == 5
    assert _longest_shared_run("nothing shared", "Fines") == 0


def test_realistic_golden_valid():
    rows = ib.load_golden(REALISTIC_PATH)
    assert 48 <= len(rows) <= 55
    for r in rows:
        assert set(r) == {"question", "expected_doc_ids", "note"}
        assert r["question"].strip() and r["note"].strip()
        assert r["expected_doc_ids"] and all(d.startswith(INDEXED_CORPORA) for d in r["expected_doc_ids"])
    if not CORPUS_DIR.is_dir():
        pytest.skip("corpus not present (data/india/indiacode is git-ignored)")
    titles = {}
    for key in INDEXED_CORPORA:
        for f in (CORPUS_DIR / key).glob("s*.json"):
            doc = json.loads(f.read_text())
            titles[doc["doc_id"]] = doc["title"]
    for r in rows:
        for doc_id in r["expected_doc_ids"]:
            assert doc_id in titles, f"unknown doc_id {doc_id}"
            run = _longest_shared_run(r["question"], titles[doc_id])
            assert run <= 3, f"{r['question']!r} copies {run} words of {titles[doc_id]!r}"


def test_cli_golden_flag():
    parser = ib.build_parser()
    assert parser.parse_args([]).golden == ib.GOLDEN_PATH
    assert parser.parse_args(["--golden", "evals/x.jsonl"]).golden == Path("evals/x.jsonl")


def test_format_results_names_golden_file():
    out = ib.format_results("india_golden_realistic.jsonl", {"vector": {"hit@5": 0.5, "mrr": 0.25}})
    assert out.splitlines()[0] == "# India retrieval benchmark: india_golden_realistic.jsonl"
    assert "| vector | 0.500 | 0.250 |" in out


def test_main_missing_golden_file_fails_fast(tmp_path, capsys):
    assert ib.main(["--golden", str(tmp_path / "missing.jsonl")]) == 1
    assert "golden file not found" in capsys.readouterr().err


def test_cached_embeddings_embed_each_question_once():
    calls = []

    class E:
        def embed_query(self, text):
            calls.append(text)
            return [1.0]

        def embed_documents(self, texts):
            return [[1.0] for _ in texts]

    cached = ib.CachedEmbeddings(E())
    assert cached.embed_query("q1") == [1.0]
    cached.embed_query("q1")
    cached.embed_query("q2")
    assert calls == ["q1", "q2"]


def test_main_uses_real_cross_encoder_for_rerank_mode(monkeypatch, tmp_path):
    """The app's default ranker keeps fusion order; the benchmark must not
    silently measure that as hybrid_rerank."""
    import src.api.main as api_main
    from src.retrieval.reranker import FusionOrderRanker

    built = []

    class FakeCE:
        def __init__(self, model_name):
            built.append(model_name)

        def rerank(self, query, candidates, *, top_n=5):
            return []

    class Deps:
        engine = object()
        embeddings = object()
        reranker = FusionOrderRanker()

    seen = {}

    def fake_run(engine, embeddings, reranker, rows, *, mode, as_of):
        seen[mode] = (reranker, embeddings)
        return {"hit@5": 0.0, "mrr": 0.0, "n": len(rows)}

    golden = tmp_path / "g.jsonl"
    golden.write_text('{"question": "q", "expected_doc_ids": ["a"], "note": ""}\n')
    monkeypatch.setattr(api_main, "_build_real_dependencies", lambda: Deps())
    monkeypatch.setattr(ib, "CrossEncoderReranker", FakeCE)
    monkeypatch.setattr(ib, "run", fake_run)
    monkeypatch.setattr(ib, "RESULTS_PATH", tmp_path / "out.md")
    assert ib.main(["--modes", "hybrid,hybrid_rerank", "--golden", str(golden)]) == 0
    assert built and isinstance(seen["hybrid_rerank"][0], FakeCE)
    assert isinstance(seen["hybrid"][1], ib.CachedEmbeddings)
    assert seen["hybrid"][1] is seen["hybrid_rerank"][1]  # one cache shared by all modes

import logging

from src.indexing.indexer import ingest_directory
from tests.fakes import FakeEmbeddings


def test_zero_documents_logs_warning(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        stats = ingest_directory(tmp_path, engine=None, embeddings=FakeEmbeddings())
    assert stats.inserted == 0
    assert any("No legal documents found" in r.message and r.levelno == logging.WARNING for r in caplog.records)

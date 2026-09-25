"""Pure-logic indexer tests that don't need a live Postgres -- see
tests/integration/test_indexer.py for the DB-backed ones."""

from src.common.models import IngestStats
from src.indexing.indexer import exit_code_for


def test_exit_code_is_zero_with_no_errors():
    assert exit_code_for(IngestStats(inserted=5, updated=2, errors=[])) == 0


def test_exit_code_is_nonzero_when_any_row_errors_even_if_others_succeeded():
    # Regression guard: `main()` used to return 0 whenever at least one row
    # succeeded, silently hiding partial-batch failures from anything that
    # only checks the process exit code.
    stats = IngestStats(inserted=10, updated=3, errors=["one bad batch"])
    assert exit_code_for(stats) == 1


def test_exit_code_is_nonzero_when_nothing_succeeded_either():
    stats = IngestStats(inserted=0, updated=0, errors=["everything failed"])
    assert exit_code_for(stats) == 1

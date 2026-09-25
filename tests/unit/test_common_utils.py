from pathlib import Path

from src.common.utils import latest_ecfr_snapshot_dirs


def test_latest_ecfr_snapshot_dirs_picks_most_recent_date_per_title(tmp_path: Path):
    for title, dates in {
        "title-12": ["2026-01-01", "2026-09-22", "2026-09-23"],
        "title-17": ["2025-05-01", "2026-02-14"],
    }.items():
        for date in dates:
            (tmp_path / "ecfr" / title / date).mkdir(parents=True)

    dirs = latest_ecfr_snapshot_dirs(tmp_path)

    assert [d.name for d in dirs] == ["2026-09-23", "2026-02-14"]
    assert [d.parent.name for d in dirs] == ["title-12", "title-17"]


def test_latest_ecfr_snapshot_dirs_skips_title_dirs_with_no_date_subdirs(tmp_path: Path):
    (tmp_path / "ecfr" / "title-12").mkdir(parents=True)
    (tmp_path / "ecfr" / "title-17" / "2026-01-01").mkdir(parents=True)

    dirs = latest_ecfr_snapshot_dirs(tmp_path)

    assert [d.name for d in dirs] == ["2026-01-01"]


def test_latest_ecfr_snapshot_dirs_returns_empty_list_when_no_ecfr_dir(tmp_path: Path):
    assert latest_ecfr_snapshot_dirs(tmp_path) == []

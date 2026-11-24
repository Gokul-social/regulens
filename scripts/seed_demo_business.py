"""Seed the synthetic "Demo Fabricators" business. Safe to run repeatedly."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import create_engine  # noqa: E402

from src.business.demo import seed_demo_business  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.db.app_schema import ensure_app_schema  # noqa: E402

if __name__ == "__main__":
    engine = create_engine(get_settings().database_url)
    ensure_app_schema(engine)
    print(seed_demo_business(engine))

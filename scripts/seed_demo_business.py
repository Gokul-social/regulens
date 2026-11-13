"""Seed the synthetic "Demo Fabricators" business. Safe to run repeatedly."""

from sqlalchemy import create_engine

from src.business.demo import seed_demo_business
from src.config import get_settings
from src.db.app_schema import ensure_app_schema

if __name__ == "__main__":
    engine = create_engine(get_settings().database_url)
    ensure_app_schema(engine)
    print(seed_demo_business(engine))

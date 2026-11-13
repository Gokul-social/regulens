"""Synthetic demo business (fake GSTIN) used for local development."""

from __future__ import annotations

from sqlalchemy import Engine, text

from src.business.models import BusinessProfile
from src.business.repo import create_business, create_user

DEMO_NAME = "Demo Fabricators"


def seed_demo_business(engine: Engine) -> int:
    """Create the demo business and its owner once; return its id."""
    with engine.connect() as conn:
        existing = conn.execute(
            text("SELECT id FROM businesses WHERE profile->>'name' = :n ORDER BY id LIMIT 1"),
            {"n": DEMO_NAME},
        ).scalar()
    if existing is not None:
        return existing
    business_id = create_business(
        engine,
        BusinessProfile(
            name=DEMO_NAME,
            gstin="33AAAAA0000A1Z5",
            legal_form="proprietorship",
            state="TN",
            gst_registered=True,
            gst_scheme="monthly",
            turnover_inr=25000000,
            employee_count=35,
            tds_deductor=True,
            tax_audit_required=True,
        ),
    )
    create_user(engine, business_id, "Demo Owner", "owner")
    return business_id

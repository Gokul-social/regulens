"""Synthetic demo business (fake GSTIN) used for local development."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from sqlalchemy import Engine, text

from src.business.models import BusinessProfile
from src.business.repo import create_business, create_user

DEMO_NAME = "Demo Fabricators"

DEMO_PROFILE = BusinessProfile(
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
)


def seed_demo_business(engine: Engine) -> int:
    """Create the demo business and its owner once; return its id."""
    with engine.connect() as conn:
        existing = conn.execute(
            text("SELECT id FROM businesses WHERE profile->>'name' = :n ORDER BY id LIMIT 1"),
            {"n": DEMO_NAME},
        ).scalar()
    if existing is not None:
        return existing
    business_id = create_business(engine, DEMO_PROFILE)
    create_user(engine, business_id, "Demo Owner", "owner")
    return business_id


# Synthetic clients and invoices for demos. Dates are relative to `today`, so a
# demo on any day shows overdue, due, paid-late and paid-on-time bills.
# (invoice_no, client, accepted days ago, agreed credit days, amount, paid days ago)
DEMO_INVOICES = [
    ("DF-101", "Alpha Engineering Ltd", 120, 30, "485000", None),
    ("DF-104", "Alpha Engineering Ltd", 75, 45, "240000", None),
    ("DF-109", "Alpha Engineering Ltd", 10, 45, "310000", None),
    ("DF-102", "Beta Tanks Pvt Ltd", 95, None, "175500", None),
    ("DF-106", "Beta Tanks Pvt Ltd", 60, 90, "220000", None),  # 90 days agreed: law caps at 45
    ("DF-103", "Gamma Wind Power", 100, 30, "360000", 40),
    ("DF-107", "Gamma Wind Power", 20, 30, "150000", None),
    ("DF-105", "Delta Process Plants", 70, 30, "95000", 45),
    ("DF-108", "Delta Process Plants", 50, 15, "128000", None),
]


def seed_demo_invoices(engine: Engine, business_id: int, today: date) -> int:
    """Add the demo invoices once; return how many were added (0 if any exist)."""
    from src.receivables.repo import create_invoices, list_invoices
    from src.receivables.service import InvoiceIn

    if list_invoices(engine, business_id):
        return 0
    invoices = []
    for no, client, accepted_ago, days, amount, paid_ago in DEMO_INVOICES:
        accepted = today - timedelta(days=accepted_ago)
        invoices.append(
            InvoiceIn(
                invoice_no=no,
                client=client,
                invoice_date=accepted + timedelta(days=2),
                acceptance_date=accepted,
                agreed_days=days,
                amount=Decimal(amount),
                paid_on=today - timedelta(days=paid_ago) if paid_ago is not None else None,
            )
        )
    return create_invoices(engine, business_id, invoices)

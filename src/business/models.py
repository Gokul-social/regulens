"""Business profile (what the rules engine needs to know) and user records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator


class BusinessProfile(BaseModel):
    name: str
    gstin: str | None = Field(default=None, pattern=r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
    legal_form: Literal["proprietorship", "partnership", "llp", "company"]
    state: str = Field(min_length=2, max_length=2)
    gst_registered: bool
    gst_scheme: Literal["monthly", "qrmp"] | None = None
    turnover_inr: int = Field(ge=0)  # last financial year
    employee_count: int = Field(ge=0)
    tds_deductor: bool
    tax_audit_required: bool

    @model_validator(mode="after")
    def _scheme_iff_registered(self) -> Self:
        if self.gst_registered != (self.gst_scheme is not None):
            raise ValueError("gst_scheme must be set if and only if gst_registered is true")
        return self


@dataclass(frozen=True)
class UserRecord:
    id: int
    business_id: int
    name: str
    role: str
    telegram_chat_id: int | None

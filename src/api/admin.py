"""Token-protected admin API for onboarding businesses and users.

Off by default: with no ADMIN_TOKEN configured every route answers 403.
"""

from __future__ import annotations

import secrets
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from src.business.models import BusinessProfile
from src.business.repo import (
    LINK_CODE_TTL,
    create_business,
    create_user,
    get_business,
    issue_link_code,
    list_businesses,
    list_users,
    update_business,
)
from src.compliance.calendar import upcoming
from src.compliance.clock import today_ist
from src.compliance.due_dates import DueItem


def require_admin(request: Request) -> None:
    token = request.app.state.deps.settings.admin_token
    if not token:
        raise HTTPException(status_code=403, detail="Admin API is disabled")
    header = request.headers.get("Authorization", "")
    scheme, _, supplied = header.partition(" ")
    if scheme != "Bearer" or not secrets.compare_digest(supplied.encode(), token.encode()):
        raise HTTPException(status_code=401, detail="Invalid admin token")


router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])


class BusinessSummary(BaseModel):
    id: int
    name: str


class UserSummary(BaseModel):
    """What the admin page shows. The Telegram chat id is deliberately left out."""

    id: int
    name: str
    role: str
    linked: bool


class NewUser(BaseModel):
    name: str
    role: Literal["owner", "admin", "ca"]


def _engine(request: Request):
    return request.app.state.deps.engine


@router.get("/businesses")
def read_businesses(request: Request) -> list[BusinessSummary]:
    return [BusinessSummary(id=i, name=n) for i, n in list_businesses(_engine(request))]


@router.post("/businesses")
def post_business(profile: BusinessProfile, request: Request) -> dict:
    return {"id": create_business(_engine(request), profile)}


@router.get("/businesses/{business_id}")
def read_business(business_id: int, request: Request) -> BusinessProfile:
    profile = get_business(_engine(request), business_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Business not found")
    return profile


@router.put("/businesses/{business_id}")
def put_business(business_id: int, profile: BusinessProfile, request: Request) -> dict:
    if not update_business(_engine(request), business_id, profile):
        raise HTTPException(status_code=404, detail="Business not found")
    return {"id": business_id}


@router.post("/businesses/{business_id}/users")
def post_user(business_id: int, body: NewUser, request: Request) -> dict:
    engine = _engine(request)
    if get_business(engine, business_id) is None:
        raise HTTPException(status_code=404, detail="Business not found")
    return {"id": create_user(engine, business_id, body.name, body.role)}


@router.get("/businesses/{business_id}/users")
def read_users(business_id: int, request: Request) -> list[UserSummary]:
    engine = _engine(request)
    if get_business(engine, business_id) is None:
        raise HTTPException(status_code=404, detail="Business not found")
    return [
        UserSummary(id=u.id, name=u.name, role=u.role, linked=u.telegram_chat_id is not None)
        for u in list_users(engine, business_id)
    ]


@router.post("/users/{user_id}/link-code")
def post_link_code(user_id: int, request: Request) -> dict:
    now = datetime.now(timezone.utc)
    try:
        code = issue_link_code(_engine(request), user_id, now)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="User not found") from exc
    return {"code": code, "expires_at": (now + LINK_CODE_TTL).isoformat()}


@router.get("/businesses/{business_id}/calendar")
def get_calendar(
    business_id: int, request: Request, days: int = Query(30, ge=1, le=366)
) -> list[DueItem]:
    profile = get_business(_engine(request), business_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Business not found")
    return upcoming(profile, request.app.state.deps.obligations, today_ist(), days)

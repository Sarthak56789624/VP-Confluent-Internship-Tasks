"""Authentication and RBAC user management endpoints."""
import json
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.core.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    require_roles,
    verify_password,
)
from database.models import AuditLog, UserRecord
from database.session import get_db

router = APIRouter(prefix="/api/v1", tags=["auth"])


class SetupAdminRequest(BaseModel):
    email: str
    full_name: str
    password: str = Field(min_length=6)


class LoginRequest(BaseModel):
    email: str
    password: str


class CreateUserRequest(BaseModel):
    email: str
    full_name: str
    password: str = Field(min_length=6)
    role: Literal["admin", "recruiter", "reviewer", "auditor"] = "recruiter"


class UpdateUserRequest(BaseModel):
    role: Optional[Literal["admin", "recruiter", "reviewer", "auditor"]] = None
    is_active: Optional[bool] = None
    full_name: Optional[str] = None


def _user_dto(u: UserRecord) -> dict:
    return {
        "id": u.id,
        "email": u.email,
        "full_name": u.full_name,
        "role": u.role,
        "is_active": u.is_active,
        "created_at": u.created_at.isoformat(),
    }


@router.get("/auth/status")
def auth_status(db: Session = Depends(get_db)) -> dict:
    """Return whether initial admin setup is required."""
    user_count = db.execute(select(func.count(UserRecord.id))).scalar_one()
    return {"initialized": user_count > 0, "user_count": user_count}


@router.post("/auth/setup-admin")
def setup_initial_admin(payload: SetupAdminRequest, db: Session = Depends(get_db)) -> dict:
    """Create the initial admin account when no users exist yet."""
    user_count = db.execute(select(func.count(UserRecord.id))).scalar_one()
    if user_count > 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="System is already initialized; please sign in.",
        )

    user = UserRecord(
        email=payload.email.strip().lower(),
        full_name=payload.full_name.strip(),
        password_hash=hash_password(payload.password),
        role="admin",
        is_active=True,
    )
    db.add(user)
    db.flush()
    db.add(
        AuditLog(
            actor=user.email,
            action="setup_initial_admin",
            resource_type="user",
            resource_id=user.id,
            details_json=json.dumps({"role": "admin"}),
        )
    )
    db.commit()
    return {"access_token": create_access_token(user), "token_type": "bearer", "user": _user_dto(user)}


@router.post("/auth/login")
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> dict:
    """Authenticate an existing user and issue a signed JWT."""
    email = payload.email.strip().lower()
    user = db.execute(select(UserRecord).where(UserRecord.email == email)).scalar_one_or_none()
    if user is None or not user.is_active or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")

    db.add(
        AuditLog(
            actor=user.email,
            action="user_login",
            resource_type="user",
            resource_id=user.id,
            details_json=json.dumps({"role": user.role}),
        )
    )
    db.commit()
    return {"access_token": create_access_token(user), "token_type": "bearer", "user": _user_dto(user)}


@router.get("/auth/me")
def me(user: UserRecord = Depends(get_current_user)) -> dict:
    return {"user": _user_dto(user)}


@router.get("/users")
def list_users(
    _admin: UserRecord = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict:
    rows = db.execute(select(UserRecord).order_by(UserRecord.created_at.desc())).scalars().all()
    return {"items": [_user_dto(u) for u in rows]}


@router.post("/users")
def create_user(
    payload: CreateUserRequest,
    admin: UserRecord = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict:
    email = payload.email.strip().lower()
    existing = db.execute(select(UserRecord).where(UserRecord.email == email)).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="User with this email already exists")

    user = UserRecord(
        email=email,
        full_name=payload.full_name.strip(),
        password_hash=hash_password(payload.password),
        role=payload.role,
        is_active=True,
    )
    db.add(user)
    db.flush()
    db.add(
        AuditLog(
            actor=admin.email,
            action="create_user",
            resource_type="user",
            resource_id=user.id,
            details_json=json.dumps({"email": email, "role": payload.role}),
        )
    )
    db.commit()
    return {"user": _user_dto(user)}


@router.patch("/users/{user_id}")
def update_user(
    user_id: str,
    payload: UpdateUserRequest,
    admin: UserRecord = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict:
    user = db.get(UserRecord, user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    demoting_admin = (
        user.role == "admin"
        and ((payload.role is not None and payload.role != "admin") or payload.is_active is False)
    )
    if demoting_admin:
        other_active_admins = db.execute(
            select(func.count(UserRecord.id)).where(
                UserRecord.id != user.id,
                UserRecord.role == "admin",
                UserRecord.is_active.is_(True),
            )
        ).scalar_one()
        if other_active_admins == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot demote or deactivate the last active admin account.",
            )

    if payload.role is not None:
        user.role = payload.role
    if payload.is_active is not None:
        user.is_active = payload.is_active
    if payload.full_name is not None:
        user.full_name = payload.full_name.strip()

    db.add(
        AuditLog(
            actor=admin.email,
            action="update_user",
            resource_type="user",
            resource_id=user.id,
            details_json=json.dumps({"role": user.role, "is_active": user.is_active}),
        )
    )
    db.commit()
    return {"user": _user_dto(user)}


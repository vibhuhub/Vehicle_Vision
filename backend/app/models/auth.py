from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class UserRecord:
    user_id: int
    username: str
    password_hash: str
    display_name: str | None
    role: str
    is_active: bool
    created_at: float
    updated_at: float
    last_login_at: float | None

    @classmethod
    def from_row(
        cls,
        row: Mapping[str, Any],
    ) -> "UserRecord":
        return cls(
            user_id=int(row["user_id"]),
            username=str(row["username"]),
            password_hash=str(row["password_hash"]),
            display_name=(
                str(row["display_name"])
                if row.get("display_name")
                is not None
                else None
            ),
            role=str(row["role"]),
            is_active=bool(row["is_active"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            last_login_at=(
                float(row["last_login_at"])
                if row.get("last_login_at")
                is not None
                else None
            ),
        )

    def public_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("password_hash", None)
        return value


@dataclass(frozen=True)
class SessionRecord:
    session_id: int
    user_id: int
    refresh_jti: str
    refresh_expires_at: float
    created_at: float
    revoked_at: float | None
    client_ip: str | None
    user_agent: str | None

    @classmethod
    def from_row(
        cls,
        row: Mapping[str, Any],
    ) -> "SessionRecord":
        return cls(
            session_id=int(row["session_id"]),
            user_id=int(row["user_id"]),
            refresh_jti=str(row["refresh_jti"]),
            refresh_expires_at=float(
                row["refresh_expires_at"]
            ),
            created_at=float(row["created_at"]),
            revoked_at=(
                float(row["revoked_at"])
                if row.get("revoked_at")
                is not None
                else None
            ),
            client_ip=(
                str(row["client_ip"])
                if row.get("client_ip")
                is not None
                else None
            ),
            user_agent=(
                str(row["user_agent"])
                if row.get("user_agent")
                is not None
                else None
            ),
        )


@dataclass(frozen=True)
class AuditLogRecord:
    audit_id: int
    user_id: int | None
    username: str | None
    action: str
    resource: str | None
    details_json: str | None
    client_ip: str | None
    created_at: float

    @classmethod
    def from_row(
        cls,
        row: Mapping[str, Any],
    ) -> "AuditLogRecord":
        return cls(
            audit_id=int(row["audit_id"]),
            user_id=(
                int(row["user_id"])
                if row.get("user_id")
                is not None
                else None
            ),
            username=(
                str(row["username"])
                if row.get("username")
                is not None
                else None
            ),
            action=str(row["action"]),
            resource=(
                str(row["resource"])
                if row.get("resource")
                is not None
                else None
            ),
            details_json=(
                str(row["details_json"])
                if row.get("details_json")
                is not None
                else None
            ),
            client_ip=(
                str(row["client_ip"])
                if row.get("client_ip")
                is not None
                else None
            ),
            created_at=float(row["created_at"]),
        )

from __future__ import annotations

from pydantic import (
    BaseModel,
    Field,
)


class LoginRequest(BaseModel):
    username: str = Field(
        min_length=1,
        max_length=128,
    )

    password: str = Field(
        min_length=1,
        max_length=1024,
    )


class RefreshTokenRequest(BaseModel):
    refresh_token: str = Field(
        min_length=16,
        max_length=8192,
    )


class LogoutRequest(BaseModel):
    refresh_token: str | None = Field(
        default=None,
        max_length=8192,
    )


class UserCreateRequest(BaseModel):
    username: str = Field(
        min_length=3,
        max_length=128,
    )

    password: str = Field(
        min_length=8,
        max_length=1024,
    )

    role: str = Field(
        default="VIEWER",
        max_length=32,
    )

    display_name: str | None = Field(
        default=None,
        max_length=256,
    )


class UserUpdateRequest(BaseModel):
    display_name: str | None = Field(
        default=None,
        max_length=256,
    )

    role: str | None = Field(
        default=None,
        max_length=32,
    )

    is_active: bool | None = None


class PasswordChangeRequest(BaseModel):
    current_password: str | None = Field(
        default=None,
        max_length=1024,
    )

    new_password: str = Field(
        min_length=8,
        max_length=1024,
    )

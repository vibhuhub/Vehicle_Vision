from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from app.auth.passwords import (
    hash_password,
    verify_password,
)
from app.auth.permissions import (
    role_has_permission,
)
from app.auth.service import (
    AuthService,
    AuthenticationError,
)
from app.auth.tokens import (
    create_token,
    decode_token,
)
from app.db.database import Database
from app.repositories.auth_repository import (
    AuthRepository,
)


def main() -> None:
    temporary_root = Path(
        tempfile.mkdtemp(
            prefix="vehiclevision_auth_test_"
        )
    )

    try:
        encoded = hash_password(
            "StrongPass123!"
        )

        assert verify_password(
            "StrongPass123!",
            encoded,
        )

        assert not verify_password(
            "wrong",
            encoded,
        )

        token, payload = create_token(
            secret_key="test-secret",
            subject="1",
            token_type="access",
            expires_in_seconds=300,
            claims={
                "role": "ADMIN",
            },
        )

        decoded = decode_token(
            token,
            secret_key="test-secret",
            expected_type="access",
        )

        assert decoded["sub"] == "1"
        assert decoded["jti"] == payload["jti"]

        db = Database(
            database_path=(
                temporary_root
                / "auth.db"
            )
        )

        repository = AuthRepository(
            db=db
        )

        service = AuthService(
            repository=repository,
            secret_key="unit-test-secret",
            access_token_seconds=300,
            refresh_token_seconds=3600,
        )

        service.initialize(
            create_default_admin=False
        )

        admin = service.create_user(
            username="admin",
            password="AdminPass123!",
            role="ADMIN",
            display_name="Admin",
            actor=None,
            client_ip="127.0.0.1",
        )

        viewer = service.create_user(
            username="viewer",
            password="ViewerPass123!",
            role="VIEWER",
            display_name="Viewer",
            actor=None,
            client_ip="127.0.0.1",
        )

        assert admin["role"] == "ADMIN"
        assert viewer["role"] == "VIEWER"

        login = service.authenticate(
            username="admin",
            password="AdminPass123!",
            client_ip="127.0.0.1",
            user_agent="test",
        )

        assert login["token_type"] == "bearer"
        assert login["access_token"]
        assert login["refresh_token"]

        actor = service.decode_access_token(
            login["access_token"]
        )

        assert actor["user"]["username"] == "admin"
        assert role_has_permission(
            actor["user"]["role"],
            "settings:write",
        )

        refreshed = service.refresh_session(
            login["refresh_token"],
            client_ip="127.0.0.1",
            user_agent="test",
        )

        assert refreshed["access_token"]
        assert refreshed["refresh_token"]

        logout = service.logout(
            refreshed["refresh_token"],
            actor=actor,
            client_ip="127.0.0.1",
        )

        assert logout["success"] is True
        assert logout["refresh_session_revoked"] is True

        try:
            service.authenticate(
                username="admin",
                password="wrong-password",
                client_ip="127.0.0.1",
                user_agent="test",
            )
            raise AssertionError(
                "Invalid password should fail."
            )
        except AuthenticationError:
            pass

        service.change_password(
            user_id=viewer["user_id"],
            current_password=None,
            new_password="ViewerPass456!",
            actor=actor,
            client_ip="127.0.0.1",
            administrator_override=True,
        )

        changed_login = service.authenticate(
            username="viewer",
            password="ViewerPass456!",
            client_ip="127.0.0.1",
            user_agent="test",
        )

        assert changed_login["user"]["role"] == "VIEWER"

        logs = repository.list_audit_logs()
        assert len(logs) >= 6

        status = service.status()
        assert status["repository"]["total_users"] == 2

        print(
            "Authentication manager test passed."
        )

    finally:
        shutil.rmtree(
            temporary_root,
            ignore_errors=True,
        )


if __name__ == "__main__":
    main()

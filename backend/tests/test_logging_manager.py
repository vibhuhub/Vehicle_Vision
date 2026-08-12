from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from app.logging_manager.context import (
    logging_context,
)
from app.logging_manager.manager import (
    LoggingManager,
)


def main() -> None:
    temporary_root = Path(
        tempfile.mkdtemp(
            prefix=(
                "vehiclevision_logging_test_"
            )
        )
    )

    try:
        manager = LoggingManager(
            log_directory=temporary_root,
            level="DEBUG",
            maximum_file_bytes=2048,
            backup_count=2,
            console_enabled=False,
            json_enabled=True,
        )

        status = manager.initialize()

        assert status["initialized"] is True
        assert temporary_root.is_dir()

        backend_logger = (
            manager.get_logger(
                "backend"
            )
        )

        recognition_logger = (
            manager.get_logger(
                "recognition"
            )
        )

        with logging_context(
            request_id="test-request",
            source="unit-test",
        ):
            backend_logger.info(
                "Backend test message."
            )

            recognition_logger.error(
                "Recognition test error."
            )

        for handler in (
            backend_logger.handlers
            + recognition_logger.handlers
        ):
            try:
                handler.flush()
            except Exception:
                pass

        backend_path = (
            temporary_root
            / "backend.log"
        )

        recognition_path = (
            temporary_root
            / "recognition.log"
        )

        errors_path = (
            temporary_root
            / "errors.log"
        )

        json_path = (
            temporary_root
            / "combined.jsonl"
        )

        assert backend_path.is_file()
        assert recognition_path.is_file()
        assert errors_path.is_file()
        assert json_path.is_file()

        backend_text = (
            backend_path.read_text(
                encoding="utf-8"
            )
        )

        assert (
            "Backend test message."
            in backend_text
        )

        assert (
            "request=test-request"
            in backend_text
        )

        errors_text = (
            errors_path.read_text(
                encoding="utf-8"
            )
        )

        assert (
            "Recognition test error."
            in errors_text
        )

        rows = manager.list_log_files()

        assert any(
            row["filename"]
            == "backend.log"
            for row in rows
        )

        tail = manager.tail(
            "backend.log",
            lines=10,
        )

        assert any(
            "Backend test message."
            in line
            for line in tail
        )

        level_result = (
            manager.set_logger_level(
                "vehiclevision.backend",
                "WARNING",
            )
        )

        assert (
            level_result["level"]
            == "WARNING"
        )

        cleared = (
            manager.clear_log_file(
                "backend.log"
            )
        )

        assert (
            cleared["cleared_bytes"]
            > 0
        )

        assert (
            backend_path.read_text(
                encoding="utf-8"
            )
            == ""
        )

        manager.shutdown()

        print(
            "Logging manager test passed."
        )

    finally:
        shutil.rmtree(
            temporary_root,
            ignore_errors=True,
        )


if __name__ == "__main__":
    main()

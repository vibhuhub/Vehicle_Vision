from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any


def delete_empty_directories(root_directory: str | Path) -> int:
    root = Path(root_directory).resolve()
    if not root.exists():
        return 0

    deleted = 0
    directories = sorted(
        (path for path in root.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    )

    for directory in directories:
        try:
            if not any(directory.iterdir()):
                directory.rmdir()
                deleted += 1
        except OSError:
            pass

    return deleted


def remove_old_evidence(
    root_directory: str | Path,
    *,
    maximum_age_days: float,
) -> dict[str, Any]:
    if maximum_age_days < 0:
        raise ValueError("maximum_age_days cannot be negative.")

    root = Path(root_directory).resolve()
    if not root.exists():
        return {
            "deleted_files": 0,
            "deleted_directories": 0,
            "freed_bytes": 0,
        }

    cutoff = time.time() - float(maximum_age_days) * 86400.0
    deleted_files = 0
    freed_bytes = 0

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            if path.stat().st_mtime < cutoff:
                freed_bytes += path.stat().st_size
                path.unlink()
                deleted_files += 1
        except OSError:
            pass

    return {
        "deleted_files": deleted_files,
        "deleted_directories": delete_empty_directories(root),
        "freed_bytes": freed_bytes,
    }


def remove_event_directory(event_directory: str | Path) -> bool:
    path = Path(event_directory).resolve()
    if not path.exists():
        return False
    shutil.rmtree(path)
    return True

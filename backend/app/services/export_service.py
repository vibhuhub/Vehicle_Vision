from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.repositories.event_repository import event_repository
from app.repositories.vehicle_repository import vehicle_repository


class ExportService:
    def __init__(self, output_directory: str | Path | None = None) -> None:
        self.output_directory = (
            Path(output_directory)
            if output_directory is not None
            else Path(settings.absolute_output_directory) / "exports"
        ).resolve()
        self.output_directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
        with path.open("w", newline="", encoding="utf-8") as handle:
            if not rows:
                handle.write("")
                return path
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def vehicles_csv(self) -> Path:
        rows = [r.to_dict() for r in vehicle_repository.list_all(limit=100000)]
        return self._write_csv(self.output_directory / "vehicles.csv", rows)

    def events_csv(self) -> Path:
        rows = [r.to_dict() for r in event_repository.list_all(limit=100000)]
        return self._write_csv(self.output_directory / "events.csv", rows)

    def vehicles_json(self) -> Path:
        path = self.output_directory / "vehicles.json"
        path.write_text(
            json.dumps([r.to_dict() for r in vehicle_repository.list_all(limit=100000)], indent=2),
            encoding="utf-8",
        )
        return path

    def events_json(self) -> Path:
        path = self.output_directory / "events.json"
        path.write_text(
            json.dumps([r.to_dict() for r in event_repository.list_all(limit=100000)], indent=2),
            encoding="utf-8",
        )
        return path


export_service = ExportService()

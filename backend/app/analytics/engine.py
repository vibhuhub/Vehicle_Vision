from __future__ import annotations

import csv
import json
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from app.analytics.helpers import (
    duration_text,
    iso_text,
    safe_float,
    safe_int,
)
from app.core.config import settings
from app.db.database import Database, database


class AnalyticsEngine:
    """
    Persistent analytics computed from the existing VehicleVision SQLite DB.

    The engine deliberately inspects table columns before querying optional
    recognition fields, so it remains compatible with the current database
    and later schema extensions.
    """

    def __init__(
        self,
        *,
        db: Database | None = None,
        export_directory: str | Path | None = None,
    ) -> None:
        self._database = db if db is not None else database

        self.export_directory = (
            Path(export_directory)
            if export_directory is not None
            else Path(settings.absolute_output_directory) / "analytics"
        ).expanduser().resolve()

        self.export_directory.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._initialized = False
        self._last_generated_at: float | None = None
        self._last_error: str | None = None

    def initialize(self) -> dict[str, Any]:
        with self._lock:
            self._database.initialize()
            self.export_directory.mkdir(parents=True, exist_ok=True)
            self._initialized = True
            self._last_error = None
            return self.status()

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            self.initialize()

    def _table_exists(self, table_name: str) -> bool:
        return bool(
            self._database.scalar(
                """
                SELECT COUNT(*)
                FROM sqlite_master
                WHERE type = 'table' AND name = ?;
                """,
                (table_name,),
                default=0,
            )
        )

    def _columns(self, table_name: str) -> set[str]:
        if not self._table_exists(table_name):
            return set()

        rows = self._database.fetch_all(
            f"PRAGMA table_info({table_name});"
        )

        names: set[str] = set()

        for row in rows:
            try:
                names.add(str(row["name"]))
            except Exception:
                try:
                    names.add(str(row[1]))
                except Exception:
                    continue

        return names

    @staticmethod
    def _range_clause(
        column: str,
        start_timestamp: float | None,
        end_timestamp: float | None,
    ) -> tuple[str, list[Any]]:
        parts: list[str] = []
        parameters: list[Any] = []

        if start_timestamp is not None:
            parts.append(f"{column} >= ?")
            parameters.append(float(start_timestamp))

        if end_timestamp is not None:
            parts.append(f"{column} <= ?")
            parameters.append(float(end_timestamp))

        if not parts:
            return "", parameters

        return " WHERE " + " AND ".join(parts), parameters

    def _event_time_column(self) -> str:
        columns = self._columns("gate_events")

        if "created_at" in columns:
            return "created_at"

        if "source_timestamp" in columns:
            return "source_timestamp"

        raise RuntimeError(
            "gate_events does not contain created_at or source_timestamp."
        )

    def event_rows(
        self,
        *,
        start_timestamp: float | None = None,
        end_timestamp: float | None = None,
    ) -> list[dict[str, Any]]:
        self._ensure_initialized()

        if not self._table_exists("gate_events"):
            return []

        time_column = self._event_time_column()
        where, parameters = self._range_clause(
            time_column,
            start_timestamp,
            end_timestamp,
        )

        rows = self._database.fetch_all(
            f"""
            SELECT *
            FROM gate_events
            {where}
            ORDER BY {time_column} ASC, event_id ASC;
            """,
            tuple(parameters),
        )

        return [dict(row) for row in rows]

    def vehicle_rows(self) -> list[dict[str, Any]]:
        self._ensure_initialized()

        if not self._table_exists("vehicles"):
            return []

        return [
            dict(row)
            for row in self._database.fetch_all(
                """
                SELECT *
                FROM vehicles
                ORDER BY vehicle_id ASC;
                """
            )
        ]

    def occupancy(self) -> dict[str, Any]:
        vehicles = self.vehicle_rows()
        inside = 0
        outside = 0
        unknown = 0

        for row in vehicles:
            if "inside" in row:
                value = bool(row.get("inside"))
            else:
                status = str(
                    row.get("current_status")
                    or row.get("vehicle_status")
                    or ""
                ).strip().upper()
                value = status == "INSIDE"

            status_text = str(
                row.get("current_status")
                or row.get("vehicle_status")
                or ""
            ).strip().upper()

            if value:
                inside += 1
            elif status_text in {"OUTSIDE", "OUT"} or "inside" in row:
                outside += 1
            else:
                unknown += 1

        return {
            "total_unique_vehicles": len(vehicles),
            "vehicles_inside": inside,
            "vehicles_outside": outside,
            "vehicles_unknown": unknown,
            "occupancy_ratio": round(
                inside / len(vehicles),
                6,
            )
            if vehicles
            else 0.0,
        }

    def traffic_summary(
        self,
        *,
        start_timestamp: float | None = None,
        end_timestamp: float | None = None,
    ) -> dict[str, Any]:
        events = self.event_rows(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        )

        in_events = sum(
            1
            for row in events
            if str(row.get("event_type", "")).upper() == "IN"
        )

        out_events = sum(
            1
            for row in events
            if str(row.get("event_type", "")).upper() == "OUT"
        )

        plates = {
            str(row.get("plate") or "").strip().upper()
            for row in events
            if str(row.get("plate") or "").strip()
        }

        vehicle_types = Counter(
            str(row.get("vehicle_type") or "unknown").lower()
            for row in events
        )

        return {
            "total_events": len(events),
            "total_in_events": in_events,
            "total_out_events": out_events,
            "net_flow": in_events - out_events,
            "unique_plates": len(plates),
            "vehicle_type_distribution": dict(vehicle_types),
            "start_timestamp": start_timestamp,
            "end_timestamp": end_timestamp,
        }

    def hourly_traffic(
        self,
        *,
        start_timestamp: float | None = None,
        end_timestamp: float | None = None,
    ) -> list[dict[str, Any]]:
        events = self.event_rows(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        )
        time_column = self._event_time_column()
        buckets: dict[str, dict[str, Any]] = {}

        for row in events:
            timestamp = row.get(time_column)
            try:
                moment = datetime.fromtimestamp(
                    float(timestamp),
                    tz=timezone.utc,
                )
            except Exception:
                continue

            key = moment.strftime("%Y-%m-%dT%H:00:00Z")
            bucket = buckets.setdefault(
                key,
                {
                    "period": key,
                    "in_events": 0,
                    "out_events": 0,
                    "total_events": 0,
                    "unique_plates": set(),
                },
            )

            event_type = str(row.get("event_type", "")).upper()

            if event_type == "IN":
                bucket["in_events"] += 1
            elif event_type == "OUT":
                bucket["out_events"] += 1

            bucket["total_events"] += 1

            plate = str(row.get("plate") or "").strip().upper()
            if plate:
                bucket["unique_plates"].add(plate)

        result: list[dict[str, Any]] = []

        for key in sorted(buckets):
            bucket = buckets[key]
            result.append(
                {
                    "period": bucket["period"],
                    "in_events": bucket["in_events"],
                    "out_events": bucket["out_events"],
                    "total_events": bucket["total_events"],
                    "unique_plates": len(bucket["unique_plates"]),
                    "net_flow": bucket["in_events"] - bucket["out_events"],
                }
            )

        return result

    def daily_traffic(
        self,
        *,
        start_timestamp: float | None = None,
        end_timestamp: float | None = None,
    ) -> list[dict[str, Any]]:
        events = self.event_rows(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        )
        time_column = self._event_time_column()
        buckets: dict[str, dict[str, Any]] = {}

        for row in events:
            try:
                moment = datetime.fromtimestamp(
                    float(row.get(time_column)),
                    tz=timezone.utc,
                )
            except Exception:
                continue

            key = moment.strftime("%Y-%m-%d")
            bucket = buckets.setdefault(
                key,
                {
                    "period": key,
                    "in_events": 0,
                    "out_events": 0,
                    "total_events": 0,
                    "unique_plates": set(),
                },
            )

            event_type = str(row.get("event_type", "")).upper()
            if event_type == "IN":
                bucket["in_events"] += 1
            elif event_type == "OUT":
                bucket["out_events"] += 1

            bucket["total_events"] += 1

            plate = str(row.get("plate") or "").strip().upper()
            if plate:
                bucket["unique_plates"].add(plate)

        return [
            {
                "period": bucket["period"],
                "in_events": bucket["in_events"],
                "out_events": bucket["out_events"],
                "total_events": bucket["total_events"],
                "unique_plates": len(bucket["unique_plates"]),
                "net_flow": bucket["in_events"] - bucket["out_events"],
            }
            for _, bucket in sorted(buckets.items())
        ]

    def monthly_traffic(
        self,
        *,
        start_timestamp: float | None = None,
        end_timestamp: float | None = None,
    ) -> list[dict[str, Any]]:
        events = self.event_rows(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        )
        time_column = self._event_time_column()
        buckets: dict[str, dict[str, Any]] = {}

        for row in events:
            try:
                moment = datetime.fromtimestamp(
                    float(row.get(time_column)),
                    tz=timezone.utc,
                )
            except Exception:
                continue

            key = moment.strftime("%Y-%m")
            bucket = buckets.setdefault(
                key,
                {
                    "period": key,
                    "in_events": 0,
                    "out_events": 0,
                    "total_events": 0,
                    "unique_plates": set(),
                },
            )

            event_type = str(row.get("event_type", "")).upper()
            if event_type == "IN":
                bucket["in_events"] += 1
            elif event_type == "OUT":
                bucket["out_events"] += 1

            bucket["total_events"] += 1

            plate = str(row.get("plate") or "").strip().upper()
            if plate:
                bucket["unique_plates"].add(plate)

        return [
            {
                "period": bucket["period"],
                "in_events": bucket["in_events"],
                "out_events": bucket["out_events"],
                "total_events": bucket["total_events"],
                "unique_plates": len(bucket["unique_plates"]),
                "net_flow": bucket["in_events"] - bucket["out_events"],
            }
            for _, bucket in sorted(buckets.items())
        ]

    def peak_hours(
        self,
        *,
        start_timestamp: float | None = None,
        end_timestamp: float | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        rows = self.hourly_traffic(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        )

        return sorted(
            rows,
            key=lambda row: (
                row["total_events"],
                row["unique_plates"],
            ),
            reverse=True,
        )[: max(1, int(limit))]

    def stay_durations(
        self,
        *,
        start_timestamp: float | None = None,
        end_timestamp: float | None = None,
    ) -> dict[str, Any]:
        events = self.event_rows(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        )

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for row in events:
            identity = str(
                row.get("vehicle_id")
                or row.get("plate")
                or "unknown"
            )
            grouped[identity].append(row)

        completed: list[dict[str, Any]] = []
        time_column = (
            "source_timestamp"
            if "source_timestamp" in self._columns("gate_events")
            else self._event_time_column()
        )

        for identity, rows in grouped.items():
            rows.sort(
                key=lambda row: (
                    safe_float(row.get(time_column)),
                    safe_int(row.get("event_id")),
                )
            )

            open_in: dict[str, Any] | None = None

            for row in rows:
                event_type = str(row.get("event_type", "")).upper()

                if event_type == "IN":
                    open_in = row
                    continue

                if event_type == "OUT" and open_in is not None:
                    in_time = safe_float(open_in.get(time_column))
                    out_time = safe_float(row.get(time_column))
                    duration = max(0.0, out_time - in_time)

                    completed.append(
                        {
                            "vehicle_identity": identity,
                            "vehicle_id": row.get("vehicle_id"),
                            "plate": row.get("plate") or open_in.get("plate"),
                            "in_event_id": open_in.get("event_id"),
                            "out_event_id": row.get("event_id"),
                            "in_time": in_time,
                            "out_time": out_time,
                            "duration_seconds": round(duration, 3),
                            "duration_text": duration_text(duration),
                        }
                    )

                    open_in = None

        durations = [
            row["duration_seconds"]
            for row in completed
        ]

        return {
            "completed_visits": len(completed),
            "average_stay_seconds": round(
                sum(durations) / len(durations),
                3,
            )
            if durations
            else 0.0,
            "minimum_stay_seconds": min(durations) if durations else 0.0,
            "maximum_stay_seconds": max(durations) if durations else 0.0,
            "visits": completed,
        }

    def recognition_metrics(
        self,
        *,
        start_timestamp: float | None = None,
        end_timestamp: float | None = None,
    ) -> dict[str, Any]:
        if not self._table_exists("recognition_logs"):
            return {
                "available": False,
                "reason": "recognition_logs table does not exist.",
            }

        columns = self._columns("recognition_logs")
        rows = [
            dict(row)
            for row in self._database.fetch_all(
                "SELECT * FROM recognition_logs ORDER BY rowid ASC;"
            )
        ]

        if not rows:
            return {
                "available": True,
                "total_attempts": 0,
                "successful_ocr_reads": 0,
                "valid_plate_results": 0,
                "plate_detection_rate": 0.0,
                "ocr_success_rate": 0.0,
                "valid_plate_rate": 0.0,
                "average_ocr_confidence": 0.0,
            }

        def truthy(row: dict[str, Any], candidates: Iterable[str]) -> bool:
            for name in candidates:
                if name in columns:
                    return bool(row.get(name))
            return False

        plate_detected = sum(
            truthy(
                row,
                ("plate_detected", "has_plate", "plate_found"),
            )
            for row in rows
        )

        ocr_success = sum(
            truthy(
                row,
                ("ocr_success", "successful_ocr", "ocr_text_valid"),
            )
            or bool(
                str(
                    row.get("ocr_text")
                    or row.get("raw_text")
                    or ""
                ).strip()
            )
            for row in rows
        )

        valid_results = sum(
            truthy(
                row,
                ("valid_plate", "is_valid", "validation_passed"),
            )
            for row in rows
        )

        confidence_values: list[float] = []

        for row in rows:
            for key in (
                "ocr_confidence",
                "best_ocr_confidence",
                "confidence",
            ):
                if key in columns and row.get(key) is not None:
                    confidence_values.append(safe_float(row.get(key)))
                    break

        total = len(rows)

        return {
            "available": True,
            "total_attempts": total,
            "plate_detections": plate_detected,
            "successful_ocr_reads": ocr_success,
            "valid_plate_results": valid_results,
            "plate_detection_rate": round(plate_detected / total, 6),
            "ocr_success_rate": round(ocr_success / total, 6),
            "valid_plate_rate": round(valid_results / total, 6),
            "average_ocr_confidence": round(
                sum(confidence_values) / len(confidence_values),
                6,
            )
            if confidence_values
            else 0.0,
            "detected_columns": sorted(columns),
        }

    def dashboard(
        self,
        *,
        start_timestamp: float | None = None,
        end_timestamp: float | None = None,
    ) -> dict[str, Any]:
        generated_at = time.time()

        payload = {
            "generated_at": generated_at,
            "generated_at_iso": iso_text(generated_at),
            "range": {
                "start_timestamp": start_timestamp,
                "end_timestamp": end_timestamp,
                "start_iso": iso_text(start_timestamp),
                "end_iso": iso_text(end_timestamp),
            },
            "occupancy": self.occupancy(),
            "traffic": self.traffic_summary(
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
            ),
            "peak_hours": self.peak_hours(
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
            ),
            "stay_durations": self.stay_durations(
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
            ),
            "recognition": self.recognition_metrics(
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
            ),
            "charts": {
                "hourly": self.hourly_traffic(
                    start_timestamp=start_timestamp,
                    end_timestamp=end_timestamp,
                ),
                "daily": self.daily_traffic(
                    start_timestamp=start_timestamp,
                    end_timestamp=end_timestamp,
                ),
                "monthly": self.monthly_traffic(
                    start_timestamp=start_timestamp,
                    end_timestamp=end_timestamp,
                ),
            },
        }

        self._last_generated_at = generated_at
        return payload

    def export_csv(
        self,
        *,
        start_timestamp: float | None = None,
        end_timestamp: float | None = None,
    ) -> Path:
        self._ensure_initialized()
        timestamp = int(time.time())
        folder = self.export_directory / f"report_{timestamp}"
        folder.mkdir(parents=True, exist_ok=True)

        datasets = {
            "hourly_traffic.csv": self.hourly_traffic(
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
            ),
            "daily_traffic.csv": self.daily_traffic(
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
            ),
            "monthly_traffic.csv": self.monthly_traffic(
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
            ),
            "stay_durations.csv": self.stay_durations(
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
            )["visits"],
        }

        for filename, rows in datasets.items():
            path = folder / filename

            with path.open("w", newline="", encoding="utf-8") as handle:
                if not rows:
                    handle.write("")
                    continue

                writer = csv.DictWriter(
                    handle,
                    fieldnames=list(rows[0]),
                )
                writer.writeheader()
                writer.writerows(rows)

        summary_path = folder / "summary.json"
        summary_path.write_text(
            json.dumps(
                self.dashboard(
                    start_timestamp=start_timestamp,
                    end_timestamp=end_timestamp,
                ),
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

        return folder

    def export_excel(
        self,
        *,
        start_timestamp: float | None = None,
        end_timestamp: float | None = None,
    ) -> Path:
        try:
            from openpyxl import Workbook
        except ImportError as exc:
            raise RuntimeError(
                "Excel export requires openpyxl."
            ) from exc

        path = self.export_directory / f"analytics_{int(time.time())}.xlsx"
        workbook = Workbook()
        workbook.remove(workbook.active)

        datasets = {
            "Overview": [
                {
                    **self.traffic_summary(
                        start_timestamp=start_timestamp,
                        end_timestamp=end_timestamp,
                    ),
                    **self.occupancy(),
                }
            ],
            "Hourly": self.hourly_traffic(
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
            ),
            "Daily": self.daily_traffic(
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
            ),
            "Monthly": self.monthly_traffic(
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
            ),
            "Stay Durations": self.stay_durations(
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
            )["visits"],
        }

        for title, rows in datasets.items():
            sheet = workbook.create_sheet(title=title[:31])

            if not rows:
                sheet.append(["No data"])
                continue

            headers = list(rows[0])
            sheet.append(headers)

            for row in rows:
                sheet.append(
                    [
                        (
                            json.dumps(row.get(header))
                            if isinstance(row.get(header), (dict, list, set))
                            else row.get(header)
                        )
                        for header in headers
                    ]
                )

            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions

            for column_cells in sheet.columns:
                maximum = max(
                    len(str(cell.value or ""))
                    for cell in column_cells
                )
                sheet.column_dimensions[
                    column_cells[0].column_letter
                ].width = min(maximum + 2, 50)

        workbook.save(path)
        return path

    def status(self) -> dict[str, Any]:
        return {
            "initialized": self._initialized,
            "export_directory": str(self.export_directory),
            "directory_exists": self.export_directory.exists(),
            "database": self._database.status(),
            "tables": {
                "vehicles": self._table_exists("vehicles"),
                "gate_events": self._table_exists("gate_events"),
                "recognition_logs": self._table_exists("recognition_logs"),
            },
            "last_generated_at": self._last_generated_at,
            "last_error": self._last_error,
        }


analytics_engine = AnalyticsEngine()

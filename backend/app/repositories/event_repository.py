from __future__ import annotations

from typing import Any

from app.db.database import Database, database
from app.models.gate_event import (
    GateEventCreate,
    GateEventRecord,
)


class EventRepository:
    """
    SQLite repository for persistent VehicleVision gate events.

    Responsibilities:
    - insert or update one IN/OUT event
    - retrieve events by ID, plate, vehicle, track, type, or time range
    - return latest event and paginated event history
    - update evidence image paths after event media is saved
    - delete events when explicitly requested
    - provide event statistics

    IN/OUT decision logic remains inside VehicleIdentityManager.
    This repository only persists and reads already-confirmed events.
    """

    def __init__(
        self,
        db: Database | None = None,
    ) -> None:
        self._database = (
            db
            if db is not None
            else database
        )

    # ========================================================
    # Initialization
    # ========================================================

    def initialize(self) -> dict[str, Any]:
        """
        Ensure the database schema exists.
        """

        return self._database.initialize()

    # ========================================================
    # Insert / upsert
    # ========================================================

    def upsert_event(
        self,
        event: GateEventCreate,
    ) -> GateEventRecord:
        """
        Insert one event or update the existing event with the same ID.
        """

        normalized = event.normalized()

        sql = """
        INSERT INTO gate_events (
            event_id,
            vehicle_id,
            plate,
            event_type,
            track_id,
            vehicle_type,
            source_timestamp,
            event_time_text,
            created_at,
            frame_id,
            frame_path,
            vehicle_crop_path,
            plate_crop_path
        )
        VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        ON CONFLICT(event_id) DO UPDATE SET
            vehicle_id = excluded.vehicle_id,
            plate = excluded.plate,
            event_type = excluded.event_type,
            track_id = excluded.track_id,
            vehicle_type = excluded.vehicle_type,
            source_timestamp = excluded.source_timestamp,
            event_time_text = excluded.event_time_text,
            created_at = excluded.created_at,
            frame_id = COALESCE(
                excluded.frame_id,
                gate_events.frame_id
            ),
            frame_path = COALESCE(
                excluded.frame_path,
                gate_events.frame_path
            ),
            vehicle_crop_path = COALESCE(
                excluded.vehicle_crop_path,
                gate_events.vehicle_crop_path
            ),
            plate_crop_path = COALESCE(
                excluded.plate_crop_path,
                gate_events.plate_crop_path
            );
        """

        try:
            self._database.execute(
                sql,
                normalized.to_parameters(),
            )

        except Exception as exc:
            raise RuntimeError(
                "Could not upsert gate event "
                f"{normalized.event_id}: {exc}"
            ) from exc

        stored = self.get_by_id(
            normalized.event_id
        )

        if stored is None:
            raise RuntimeError(
                "Gate-event upsert completed but the stored "
                "record could not be read."
            )

        return stored

    def insert_event(
        self,
        event: GateEventCreate,
    ) -> GateEventRecord:
        """
        Insert one event and fail if event_id already exists.
        """

        normalized = event.normalized()

        sql = """
        INSERT INTO gate_events (
            event_id,
            vehicle_id,
            plate,
            event_type,
            track_id,
            vehicle_type,
            source_timestamp,
            event_time_text,
            created_at,
            frame_id,
            frame_path,
            vehicle_crop_path,
            plate_crop_path
        )
        VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        );
        """

        try:
            self._database.execute(
                sql,
                normalized.to_parameters(),
            )

        except Exception as exc:
            raise RuntimeError(
                "Could not insert gate event "
                f"{normalized.event_id}: {exc}"
            ) from exc

        stored = self.get_by_id(
            normalized.event_id
        )

        if stored is None:
            raise RuntimeError(
                "Gate-event insert completed but the stored "
                "record could not be read."
            )

        return stored

    def upsert_event_from_identity_event(
        self,
        event: Any,
        *,
        frame_id: int | None = None,
        frame_path: str | None = None,
        vehicle_crop_path: str | None = None,
        plate_crop_path: str | None = None,
    ) -> GateEventRecord:
        """
        Persist one in-memory VehicleGateEvent object.
        """

        create_model = GateEventCreate(
            event_id=int(
                event.event_id
            ),
            vehicle_id=int(
                event.vehicle_id
            ),
            plate=str(
                event.plate
            ),
            event_type=str(
                event.event_type
            ),
            track_id=int(
                event.track_id
            ),
            vehicle_type=getattr(
                event,
                "vehicle_type",
                None,
            ),
            source_timestamp=float(
                event.source_timestamp
            ),
            event_time_text=getattr(
                event,
                "event_time_text",
                None,
            ),
            created_at=float(
                event.created_at
            ),
            frame_id=frame_id,
            frame_path=frame_path,
            vehicle_crop_path=(
                vehicle_crop_path
            ),
            plate_crop_path=(
                plate_crop_path
            ),
        )

        return self.upsert_event(
            create_model
        )

    def insert_many(
        self,
        events: list[GateEventCreate],
    ) -> int:
        """
        Insert or update multiple events in one transaction.
        """

        if not events:
            return 0

        normalized = [
            event.normalized()
            for event in events
        ]

        sql = """
        INSERT INTO gate_events (
            event_id,
            vehicle_id,
            plate,
            event_type,
            track_id,
            vehicle_type,
            source_timestamp,
            event_time_text,
            created_at,
            frame_id,
            frame_path,
            vehicle_crop_path,
            plate_crop_path
        )
        VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        ON CONFLICT(event_id) DO UPDATE SET
            vehicle_id = excluded.vehicle_id,
            plate = excluded.plate,
            event_type = excluded.event_type,
            track_id = excluded.track_id,
            vehicle_type = excluded.vehicle_type,
            source_timestamp = excluded.source_timestamp,
            event_time_text = excluded.event_time_text,
            created_at = excluded.created_at,
            frame_id = COALESCE(
                excluded.frame_id,
                gate_events.frame_id
            ),
            frame_path = COALESCE(
                excluded.frame_path,
                gate_events.frame_path
            ),
            vehicle_crop_path = COALESCE(
                excluded.vehicle_crop_path,
                gate_events.vehicle_crop_path
            ),
            plate_crop_path = COALESCE(
                excluded.plate_crop_path,
                gate_events.plate_crop_path
            );
        """

        return self._database.execute_many(
            sql,
            [
                item.to_parameters()
                for item in normalized
            ],
        )

    # ========================================================
    # Lookup
    # ========================================================

    def get_by_id(
        self,
        event_id: int,
    ) -> GateEventRecord | None:
        row = self._database.fetch_one(
            """
            SELECT *
            FROM gate_events
            WHERE event_id = ?;
            """,
            (
                int(event_id),
            ),
        )

        return (
            GateEventRecord.from_row(row)
            if row is not None
            else None
        )

    def latest(
        self,
    ) -> GateEventRecord | None:
        row = self._database.fetch_one(
            """
            SELECT *
            FROM gate_events
            ORDER BY
                source_timestamp DESC,
                event_id DESC
            LIMIT 1;
            """
        )

        return (
            GateEventRecord.from_row(row)
            if row is not None
            else None
        )

    def latest_for_vehicle(
        self,
        vehicle_id: int,
    ) -> GateEventRecord | None:
        row = self._database.fetch_one(
            """
            SELECT *
            FROM gate_events
            WHERE vehicle_id = ?
            ORDER BY
                source_timestamp DESC,
                event_id DESC
            LIMIT 1;
            """,
            (
                int(vehicle_id),
            ),
        )

        return (
            GateEventRecord.from_row(row)
            if row is not None
            else None
        )

    def latest_for_plate(
        self,
        plate: str,
    ) -> GateEventRecord | None:
        cleaned_plate = self._clean_plate(
            plate
        )

        if not cleaned_plate:
            return None

        row = self._database.fetch_one(
            """
            SELECT *
            FROM gate_events
            WHERE plate = ?
            ORDER BY
                source_timestamp DESC,
                event_id DESC
            LIMIT 1;
            """,
            (
                cleaned_plate,
            ),
        )

        return (
            GateEventRecord.from_row(row)
            if row is not None
            else None
        )

    # ========================================================
    # Listing and filtering
    # ========================================================

    def list_all(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        newest_first: bool = True,
    ) -> list[GateEventRecord]:
        order = (
            "DESC"
            if newest_first
            else "ASC"
        )

        rows = self._database.fetch_all(
            f"""
            SELECT *
            FROM gate_events
            ORDER BY
                source_timestamp {order},
                event_id {order}
            LIMIT ? OFFSET ?;
            """,
            (
                max(1, int(limit)),
                max(0, int(offset)),
            ),
        )

        return [
            GateEventRecord.from_row(row)
            for row in rows
        ]

    def list_by_type(
        self,
        event_type: str,
        *,
        limit: int = 100,
        offset: int = 0,
        newest_first: bool = True,
    ) -> list[GateEventRecord]:
        normalized_type = self._normalize_event_type(
            event_type
        )

        order = (
            "DESC"
            if newest_first
            else "ASC"
        )

        rows = self._database.fetch_all(
            f"""
            SELECT *
            FROM gate_events
            WHERE event_type = ?
            ORDER BY
                source_timestamp {order},
                event_id {order}
            LIMIT ? OFFSET ?;
            """,
            (
                normalized_type,
                max(1, int(limit)),
                max(0, int(offset)),
            ),
        )

        return [
            GateEventRecord.from_row(row)
            for row in rows
        ]

    def list_in(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        newest_first: bool = True,
    ) -> list[GateEventRecord]:
        return self.list_by_type(
            "IN",
            limit=limit,
            offset=offset,
            newest_first=newest_first,
        )

    def list_out(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        newest_first: bool = True,
    ) -> list[GateEventRecord]:
        return self.list_by_type(
            "OUT",
            limit=limit,
            offset=offset,
            newest_first=newest_first,
        )

    def list_by_vehicle(
        self,
        vehicle_id: int,
        *,
        limit: int = 100,
        offset: int = 0,
        newest_first: bool = True,
    ) -> list[GateEventRecord]:
        order = (
            "DESC"
            if newest_first
            else "ASC"
        )

        rows = self._database.fetch_all(
            f"""
            SELECT *
            FROM gate_events
            WHERE vehicle_id = ?
            ORDER BY
                source_timestamp {order},
                event_id {order}
            LIMIT ? OFFSET ?;
            """,
            (
                int(vehicle_id),
                max(1, int(limit)),
                max(0, int(offset)),
            ),
        )

        return [
            GateEventRecord.from_row(row)
            for row in rows
        ]

    def list_by_plate(
        self,
        plate: str,
        *,
        limit: int = 100,
        offset: int = 0,
        newest_first: bool = True,
        partial_match: bool = False,
    ) -> list[GateEventRecord]:
        cleaned_plate = self._clean_plate(
            plate
        )

        if not cleaned_plate:
            return []

        order = (
            "DESC"
            if newest_first
            else "ASC"
        )

        operator = (
            "LIKE"
            if partial_match
            else "="
        )

        parameter = (
            f"%{cleaned_plate}%"
            if partial_match
            else cleaned_plate
        )

        rows = self._database.fetch_all(
            f"""
            SELECT *
            FROM gate_events
            WHERE plate {operator} ?
            ORDER BY
                source_timestamp {order},
                event_id {order}
            LIMIT ? OFFSET ?;
            """,
            (
                parameter,
                max(1, int(limit)),
                max(0, int(offset)),
            ),
        )

        return [
            GateEventRecord.from_row(row)
            for row in rows
        ]

    def list_by_track(
        self,
        track_id: int,
        *,
        newest_first: bool = True,
    ) -> list[GateEventRecord]:
        order = (
            "DESC"
            if newest_first
            else "ASC"
        )

        rows = self._database.fetch_all(
            f"""
            SELECT *
            FROM gate_events
            WHERE track_id = ?
            ORDER BY
                source_timestamp {order},
                event_id {order};
            """,
            (
                int(track_id),
            ),
        )

        return [
            GateEventRecord.from_row(row)
            for row in rows
        ]

    def list_by_time_range(
        self,
        *,
        start_time: float | None = None,
        end_time: float | None = None,
        event_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
        newest_first: bool = True,
    ) -> list[GateEventRecord]:
        """
        Return events filtered by video/source timestamp.
        """

        if (
            start_time is not None
            and end_time is not None
            and float(start_time) > float(end_time)
        ):
            raise ValueError(
                "start_time cannot be greater than end_time."
            )

        conditions: list[str] = []
        parameters: list[Any] = []

        if start_time is not None:
            conditions.append(
                "source_timestamp >= ?"
            )
            parameters.append(
                max(0.0, float(start_time))
            )

        if end_time is not None:
            conditions.append(
                "source_timestamp <= ?"
            )
            parameters.append(
                max(0.0, float(end_time))
            )

        if event_type is not None:
            conditions.append(
                "event_type = ?"
            )
            parameters.append(
                self._normalize_event_type(
                    event_type
                )
            )

        where_clause = (
            "WHERE " + " AND ".join(conditions)
            if conditions
            else ""
        )

        order = (
            "DESC"
            if newest_first
            else "ASC"
        )

        parameters.extend(
            [
                max(1, int(limit)),
                max(0, int(offset)),
            ]
        )

        rows = self._database.fetch_all(
            f"""
            SELECT *
            FROM gate_events
            {where_clause}
            ORDER BY
                source_timestamp {order},
                event_id {order}
            LIMIT ? OFFSET ?;
            """,
            tuple(parameters),
        )

        return [
            GateEventRecord.from_row(row)
            for row in rows
        ]

    def search(
        self,
        *,
        event_type: str | None = None,
        plate: str | None = None,
        vehicle_id: int | None = None,
        vehicle_type: str | None = None,
        track_id: int | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        limit: int = 100,
        offset: int = 0,
        newest_first: bool = True,
    ) -> list[GateEventRecord]:
        """
        Flexible database-backed event search.
        """

        if (
            start_time is not None
            and end_time is not None
            and float(start_time) > float(end_time)
        ):
            raise ValueError(
                "start_time cannot be greater than end_time."
            )

        conditions: list[str] = []
        parameters: list[Any] = []

        if event_type is not None:
            conditions.append(
                "event_type = ?"
            )
            parameters.append(
                self._normalize_event_type(
                    event_type
                )
            )

        if plate:
            cleaned_plate = self._clean_plate(
                plate
            )

            if cleaned_plate:
                conditions.append(
                    "plate LIKE ?"
                )
                parameters.append(
                    f"%{cleaned_plate}%"
                )

        if vehicle_id is not None:
            conditions.append(
                "vehicle_id = ?"
            )
            parameters.append(
                int(vehicle_id)
            )

        if vehicle_type:
            conditions.append(
                "LOWER(COALESCE(vehicle_type, '')) = ?"
            )
            parameters.append(
                str(vehicle_type).strip().lower()
            )

        if track_id is not None:
            conditions.append(
                "track_id = ?"
            )
            parameters.append(
                int(track_id)
            )

        if start_time is not None:
            conditions.append(
                "source_timestamp >= ?"
            )
            parameters.append(
                max(0.0, float(start_time))
            )

        if end_time is not None:
            conditions.append(
                "source_timestamp <= ?"
            )
            parameters.append(
                max(0.0, float(end_time))
            )

        where_clause = (
            "WHERE " + " AND ".join(conditions)
            if conditions
            else ""
        )

        order = (
            "DESC"
            if newest_first
            else "ASC"
        )

        parameters.extend(
            [
                max(1, int(limit)),
                max(0, int(offset)),
            ]
        )

        rows = self._database.fetch_all(
            f"""
            SELECT *
            FROM gate_events
            {where_clause}
            ORDER BY
                source_timestamp {order},
                event_id {order}
            LIMIT ? OFFSET ?;
            """,
            tuple(parameters),
        )

        return [
            GateEventRecord.from_row(row)
            for row in rows
        ]

    # ========================================================
    # Evidence path updates
    # ========================================================

    def update_evidence_paths(
        self,
        *,
        event_id: int,
        frame_id: int | None = None,
        frame_path: str | None = None,
        vehicle_crop_path: str | None = None,
        plate_crop_path: str | None = None,
    ) -> GateEventRecord | None:
        """
        Add or replace saved evidence paths for one event.
        """

        affected = self._database.execute(
            """
            UPDATE gate_events
            SET
                frame_id = COALESCE(?, frame_id),
                frame_path = COALESCE(?, frame_path),
                vehicle_crop_path = COALESCE(
                    ?,
                    vehicle_crop_path
                ),
                plate_crop_path = COALESCE(
                    ?,
                    plate_crop_path
                )
            WHERE event_id = ?;
            """,
            (
                frame_id,
                frame_path,
                vehicle_crop_path,
                plate_crop_path,
                int(event_id),
            ),
        )

        if affected <= 0:
            return None

        return self.get_by_id(
            event_id
        )

    # ========================================================
    # Counts and statistics
    # ========================================================

    def count_all(self) -> int:
        return int(
            self._database.scalar(
                "SELECT COUNT(*) FROM gate_events;",
                default=0,
            )
        )

    def count_by_type(
        self,
        event_type: str,
    ) -> int:
        normalized_type = self._normalize_event_type(
            event_type
        )

        return int(
            self._database.scalar(
                """
                SELECT COUNT(*)
                FROM gate_events
                WHERE event_type = ?;
                """,
                (
                    normalized_type,
                ),
                default=0,
            )
        )

    def count_in(self) -> int:
        return self.count_by_type(
            "IN"
        )

    def count_out(self) -> int:
        return self.count_by_type(
            "OUT"
        )

    def count_for_vehicle(
        self,
        vehicle_id: int,
    ) -> int:
        return int(
            self._database.scalar(
                """
                SELECT COUNT(*)
                FROM gate_events
                WHERE vehicle_id = ?;
                """,
                (
                    int(vehicle_id),
                ),
                default=0,
            )
        )

    def statistics(self) -> dict[str, Any]:
        latest_event = self.latest()

        return {
            "total_events": self.count_all(),
            "total_in_events": self.count_in(),
            "total_out_events": self.count_out(),
            "latest_event": (
                latest_event.to_dict()
                if latest_event is not None
                else None
            ),
            "database": self._database.status(),
        }

    # ========================================================
    # Delete
    # ========================================================

    def delete_event(
        self,
        event_id: int,
    ) -> bool:
        affected = self._database.execute(
            """
            DELETE FROM gate_events
            WHERE event_id = ?;
            """,
            (
                int(event_id),
            ),
        )

        return affected > 0

    def delete_for_vehicle(
        self,
        vehicle_id: int,
    ) -> int:
        return self._database.execute(
            """
            DELETE FROM gate_events
            WHERE vehicle_id = ?;
            """,
            (
                int(vehicle_id),
            ),
        )

    def delete_all(self) -> int:
        count = self.count_all()

        self._database.execute(
            "DELETE FROM gate_events;"
        )

        return count

    # ========================================================
    # Utility
    # ========================================================

    @staticmethod
    def _clean_plate(
        plate: str,
    ) -> str:
        return "".join(
            character
            for character in str(
                plate or ""
            ).upper()
            if character.isalnum()
        )

    @staticmethod
    def _normalize_event_type(
        event_type: str,
    ) -> str:
        normalized = str(
            event_type or ""
        ).strip().upper()

        if normalized not in {
            "IN",
            "OUT",
        }:
            raise ValueError(
                "event_type must be IN or OUT."
            )

        return normalized


event_repository = EventRepository()
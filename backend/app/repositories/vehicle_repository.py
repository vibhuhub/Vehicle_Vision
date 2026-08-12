from __future__ import annotations

import time
from typing import Any

from app.db.database import Database, database
from app.models.vehicle import (
    VehicleAppearanceCreate,
    VehicleAppearanceRecord,
    VehicleCreate,
    VehicleRecord,
)


class VehicleRepository:
    """
    SQLite repository for persistent vehicles and track appearances.

    Responsibilities:
    - insert or update one vehicle identity
    - insert or update one track appearance
    - retrieve vehicles by ID or plate
    - list inside/outside/all vehicles
    - retrieve appearance history
    - delete vehicle records when explicitly requested
    - provide repository statistics

    This repository does not decide whether an appearance is IN or OUT.
    That logic remains in VehicleIdentityManager.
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
        Ensure the database and schema are ready.
        """

        return self._database.initialize()

    # ========================================================
    # Vehicle upsert
    # ========================================================

    def upsert_vehicle(
        self,
        vehicle: VehicleCreate,
    ) -> VehicleRecord:
        """
        Insert a new vehicle or update the existing record.

        Matching is performed using vehicle_id and the unique plate.
        """

        normalized = vehicle.normalized()

        sql = """
        INSERT INTO vehicles (
            vehicle_id,
            plate,
            vehicle_type,
            current_status,
            inside,
            appearance_count,
            visit_count,
            completed_visit_count,
            first_seen_seconds,
            last_seen_seconds,
            last_in_time,
            last_out_time,
            first_seen_at,
            last_seen_at,
            latest_vehicle_type,
            current_track_id,
            created_at,
            updated_at
        )
        VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        ON CONFLICT(vehicle_id) DO UPDATE SET
            plate = excluded.plate,
            vehicle_type = excluded.vehicle_type,
            current_status = excluded.current_status,
            inside = excluded.inside,
            appearance_count = excluded.appearance_count,
            visit_count = excluded.visit_count,
            completed_visit_count = excluded.completed_visit_count,
            first_seen_seconds = MIN(
                vehicles.first_seen_seconds,
                excluded.first_seen_seconds
            ),
            last_seen_seconds = MAX(
                vehicles.last_seen_seconds,
                excluded.last_seen_seconds
            ),
            last_in_time = excluded.last_in_time,
            last_out_time = excluded.last_out_time,
            first_seen_at = MIN(
                vehicles.first_seen_at,
                excluded.first_seen_at
            ),
            last_seen_at = MAX(
                vehicles.last_seen_at,
                excluded.last_seen_at
            ),
            latest_vehicle_type = excluded.latest_vehicle_type,
            current_track_id = excluded.current_track_id,
            updated_at = excluded.updated_at;
        """

        try:
            self._database.execute(
                sql,
                normalized.to_parameters(),
            )

        except Exception as exc:
            raise RuntimeError(
                "Could not upsert vehicle "
                f"{normalized.plate}: {exc}"
            ) from exc

        stored = self.get_by_id(
            normalized.vehicle_id
        )

        if stored is None:
            raise RuntimeError(
                "Vehicle upsert completed but the stored "
                "record could not be read."
            )

        return stored

    def upsert_vehicle_from_identity(
        self,
        identity: Any,
    ) -> VehicleRecord:
        """
        Persist one in-memory VehicleIdentity object.

        The object is expected to expose the fields produced by
        VehicleIdentityManager.
        """

        now = time.time()

        created_at = float(
            getattr(
                identity,
                "first_seen_at",
                now,
            )
        )

        updated_at = float(
            getattr(
                identity,
                "last_seen_at",
                now,
            )
        )

        vehicle = VehicleCreate(
            vehicle_id=int(
                identity.vehicle_id
            ),
            plate=str(
                identity.plate
            ),
            vehicle_type=getattr(
                identity,
                "latest_vehicle_type",
                None,
            ),
            current_status=str(
                identity.current_status
            ),
            inside=bool(
                identity.inside
            ),
            appearance_count=int(
                identity.appearance_count
            ),
            visit_count=int(
                identity.visit_count
            ),
            completed_visit_count=int(
                identity.completed_visit_count
            ),
            first_seen_seconds=float(
                identity.first_seen_seconds
            ),
            last_seen_seconds=float(
                identity.last_seen_seconds
            ),
            last_in_time=getattr(
                identity,
                "last_in_time",
                None,
            ),
            last_out_time=getattr(
                identity,
                "last_out_time",
                None,
            ),
            first_seen_at=created_at,
            last_seen_at=updated_at,
            latest_vehicle_type=getattr(
                identity,
                "latest_vehicle_type",
                None,
            ),
            current_track_id=getattr(
                identity,
                "current_track_id",
                None,
            ),
            created_at=created_at,
            updated_at=updated_at,
        )

        return self.upsert_vehicle(vehicle)

    # ========================================================
    # Appearance upsert
    # ========================================================

    def upsert_appearance(
        self,
        appearance: VehicleAppearanceCreate,
    ) -> VehicleAppearanceRecord:
        """
        Insert or update one vehicle track appearance.

        The unique key is (vehicle_id, track_id).
        """

        normalized = appearance.normalized()

        sql = """
        INSERT INTO vehicle_appearances (
            vehicle_id,
            track_id,
            vehicle_type,
            first_seen_seconds,
            last_seen_seconds,
            first_seen_at,
            last_seen_at,
            best_plate_confidence,
            best_ocr_confidence,
            best_consensus_confidence,
            best_plate_crop_path,
            best_vehicle_crop_path,
            created_at,
            updated_at
        )
        VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?
        )
        ON CONFLICT(vehicle_id, track_id) DO UPDATE SET
            vehicle_type = excluded.vehicle_type,
            first_seen_seconds = MIN(
                vehicle_appearances.first_seen_seconds,
                excluded.first_seen_seconds
            ),
            last_seen_seconds = MAX(
                vehicle_appearances.last_seen_seconds,
                excluded.last_seen_seconds
            ),
            first_seen_at = MIN(
                vehicle_appearances.first_seen_at,
                excluded.first_seen_at
            ),
            last_seen_at = MAX(
                vehicle_appearances.last_seen_at,
                excluded.last_seen_at
            ),
            best_plate_confidence = MAX(
                vehicle_appearances.best_plate_confidence,
                excluded.best_plate_confidence
            ),
            best_ocr_confidence = MAX(
                vehicle_appearances.best_ocr_confidence,
                excluded.best_ocr_confidence
            ),
            best_consensus_confidence = MAX(
                vehicle_appearances.best_consensus_confidence,
                excluded.best_consensus_confidence
            ),
            best_plate_crop_path = COALESCE(
                excluded.best_plate_crop_path,
                vehicle_appearances.best_plate_crop_path
            ),
            best_vehicle_crop_path = COALESCE(
                excluded.best_vehicle_crop_path,
                vehicle_appearances.best_vehicle_crop_path
            ),
            updated_at = excluded.updated_at;
        """

        try:
            self._database.execute(
                sql,
                normalized.to_parameters(),
            )

        except Exception as exc:
            raise RuntimeError(
                "Could not upsert vehicle appearance "
                f"for vehicle {normalized.vehicle_id}, "
                f"track {normalized.track_id}: {exc}"
            ) from exc

        stored = self.get_appearance(
            vehicle_id=normalized.vehicle_id,
            track_id=normalized.track_id,
        )

        if stored is None:
            raise RuntimeError(
                "Appearance upsert completed but the stored "
                "record could not be read."
            )

        return stored

    def upsert_appearance_from_state(
        self,
        *,
        vehicle_id: int,
        track_state: Any,
        vehicle_type: str | None = None,
        best_plate_crop_path: str | None = None,
        best_vehicle_crop_path: str | None = None,
    ) -> VehicleAppearanceRecord:
        """
        Persist one TrackRecognitionState object.
        """

        now = time.time()

        appearance = VehicleAppearanceCreate(
            vehicle_id=vehicle_id,
            track_id=int(
                track_state.track_id
            ),
            vehicle_type=(
                vehicle_type
                or getattr(
                    track_state,
                    "vehicle_type",
                    None,
                )
            ),
            first_seen_seconds=float(
                track_state.first_seen_seconds
            ),
            last_seen_seconds=float(
                track_state.last_seen_seconds
            ),
            first_seen_at=float(
                getattr(
                    track_state,
                    "first_seen_at",
                    now,
                )
            ),
            last_seen_at=float(
                getattr(
                    track_state,
                    "last_updated_at",
                    now,
                )
            ),
            best_plate_confidence=float(
                getattr(
                    track_state,
                    "best_plate_confidence",
                    0.0,
                )
            ),
            best_ocr_confidence=float(
                getattr(
                    track_state,
                    "best_ocr_confidence",
                    0.0,
                )
            ),
            best_consensus_confidence=float(
                getattr(
                    track_state,
                    "consensus_confidence",
                    0.0,
                )
            ),
            best_plate_crop_path=(
                best_plate_crop_path
            ),
            best_vehicle_crop_path=(
                best_vehicle_crop_path
            ),
            created_at=now,
            updated_at=now,
        )

        return self.upsert_appearance(
            appearance
        )

    # ========================================================
    # Vehicle lookup
    # ========================================================

    def get_by_id(
        self,
        vehicle_id: int,
    ) -> VehicleRecord | None:
        row = self._database.fetch_one(
            """
            SELECT *
            FROM vehicles
            WHERE vehicle_id = ?;
            """,
            (
                int(vehicle_id),
            ),
        )

        return (
            VehicleRecord.from_row(row)
            if row is not None
            else None
        )

    def get_by_plate(
        self,
        plate: str,
    ) -> VehicleRecord | None:
        cleaned_plate = self._clean_plate(
            plate
        )

        if not cleaned_plate:
            return None

        row = self._database.fetch_one(
            """
            SELECT *
            FROM vehicles
            WHERE plate = ?;
            """,
            (
                cleaned_plate,
            ),
        )

        return (
            VehicleRecord.from_row(row)
            if row is not None
            else None
        )

    def exists_by_id(
        self,
        vehicle_id: int,
    ) -> bool:
        count = self._database.scalar(
            """
            SELECT COUNT(*)
            FROM vehicles
            WHERE vehicle_id = ?;
            """,
            (
                int(vehicle_id),
            ),
            default=0,
        )

        return int(count) > 0

    def exists_by_plate(
        self,
        plate: str,
    ) -> bool:
        cleaned_plate = self._clean_plate(
            plate
        )

        if not cleaned_plate:
            return False

        count = self._database.scalar(
            """
            SELECT COUNT(*)
            FROM vehicles
            WHERE plate = ?;
            """,
            (
                cleaned_plate,
            ),
            default=0,
        )

        return int(count) > 0

    # ========================================================
    # Vehicle listing
    # ========================================================

    def list_all(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        newest_first: bool = True,
    ) -> list[VehicleRecord]:
        order = (
            "DESC"
            if newest_first
            else "ASC"
        )

        rows = self._database.fetch_all(
            f"""
            SELECT *
            FROM vehicles
            ORDER BY
                last_seen_seconds {order},
                vehicle_id {order}
            LIMIT ? OFFSET ?;
            """,
            (
                max(1, int(limit)),
                max(0, int(offset)),
            ),
        )

        return [
            VehicleRecord.from_row(row)
            for row in rows
        ]

    def list_inside(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[VehicleRecord]:
        rows = self._database.fetch_all(
            """
            SELECT *
            FROM vehicles
            WHERE inside = 1
            ORDER BY
                last_seen_seconds DESC,
                vehicle_id DESC
            LIMIT ? OFFSET ?;
            """,
            (
                max(1, int(limit)),
                max(0, int(offset)),
            ),
        )

        return [
            VehicleRecord.from_row(row)
            for row in rows
        ]

    def list_outside(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[VehicleRecord]:
        rows = self._database.fetch_all(
            """
            SELECT *
            FROM vehicles
            WHERE inside = 0
            ORDER BY
                last_seen_seconds DESC,
                vehicle_id DESC
            LIMIT ? OFFSET ?;
            """,
            (
                max(1, int(limit)),
                max(0, int(offset)),
            ),
        )

        return [
            VehicleRecord.from_row(row)
            for row in rows
        ]

    def search_by_plate(
        self,
        plate_fragment: str,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[VehicleRecord]:
        cleaned_fragment = (
            self._clean_plate(
                plate_fragment
            )
        )

        if not cleaned_fragment:
            return []

        rows = self._database.fetch_all(
            """
            SELECT *
            FROM vehicles
            WHERE plate LIKE ?
            ORDER BY
                last_seen_seconds DESC,
                vehicle_id DESC
            LIMIT ? OFFSET ?;
            """,
            (
                f"%{cleaned_fragment}%",
                max(1, int(limit)),
                max(0, int(offset)),
            ),
        )

        return [
            VehicleRecord.from_row(row)
            for row in rows
        ]

    def count_all(self) -> int:
        return int(
            self._database.scalar(
                "SELECT COUNT(*) FROM vehicles;",
                default=0,
            )
        )

    def count_inside(self) -> int:
        return int(
            self._database.scalar(
                """
                SELECT COUNT(*)
                FROM vehicles
                WHERE inside = 1;
                """,
                default=0,
            )
        )

    def count_outside(self) -> int:
        return int(
            self._database.scalar(
                """
                SELECT COUNT(*)
                FROM vehicles
                WHERE inside = 0;
                """,
                default=0,
            )
        )

    # ========================================================
    # Appearance lookup
    # ========================================================

    def get_appearance(
        self,
        *,
        vehicle_id: int,
        track_id: int,
    ) -> VehicleAppearanceRecord | None:
        row = self._database.fetch_one(
            """
            SELECT *
            FROM vehicle_appearances
            WHERE vehicle_id = ?
              AND track_id = ?;
            """,
            (
                int(vehicle_id),
                int(track_id),
            ),
        )

        return (
            VehicleAppearanceRecord.from_row(
                row
            )
            if row is not None
            else None
        )

    def list_appearances(
        self,
        vehicle_id: int,
        *,
        newest_first: bool = False,
    ) -> list[VehicleAppearanceRecord]:
        order = (
            "DESC"
            if newest_first
            else "ASC"
        )

        rows = self._database.fetch_all(
            f"""
            SELECT *
            FROM vehicle_appearances
            WHERE vehicle_id = ?
            ORDER BY
                first_seen_seconds {order},
                appearance_id {order};
            """,
            (
                int(vehicle_id),
            ),
        )

        return [
            VehicleAppearanceRecord.from_row(
                row
            )
            for row in rows
        ]

    def count_appearances(
        self,
        vehicle_id: int,
    ) -> int:
        return int(
            self._database.scalar(
                """
                SELECT COUNT(*)
                FROM vehicle_appearances
                WHERE vehicle_id = ?;
                """,
                (
                    int(vehicle_id),
                ),
                default=0,
            )
        )

    # ========================================================
    # Updates
    # ========================================================

    def update_inside_status(
        self,
        *,
        vehicle_id: int,
        inside: bool,
        event_time: float | None = None,
    ) -> VehicleRecord | None:
        now = time.time()

        status_text = (
            "INSIDE"
            if inside
            else "OUTSIDE"
        )

        if inside:
            sql = """
            UPDATE vehicles
            SET
                inside = 1,
                current_status = 'INSIDE',
                last_in_time = COALESCE(?, last_in_time),
                updated_at = ?
            WHERE vehicle_id = ?;
            """

        else:
            sql = """
            UPDATE vehicles
            SET
                inside = 0,
                current_status = 'OUTSIDE',
                last_out_time = COALESCE(?, last_out_time),
                updated_at = ?
            WHERE vehicle_id = ?;
            """

        affected = self._database.execute(
            sql,
            (
                event_time,
                now,
                int(vehicle_id),
            ),
        )

        if affected <= 0:
            return None

        stored = self.get_by_id(
            vehicle_id
        )

        if (
            stored is not None
            and stored.current_status
            != status_text
        ):
            raise RuntimeError(
                "Vehicle status update was not persisted correctly."
            )

        return stored

    def update_last_seen(
        self,
        *,
        vehicle_id: int,
        last_seen_seconds: float,
        current_track_id: int | None = None,
        vehicle_type: str | None = None,
    ) -> VehicleRecord | None:
        now = time.time()

        affected = self._database.execute(
            """
            UPDATE vehicles
            SET
                last_seen_seconds = MAX(
                    last_seen_seconds,
                    ?
                ),
                last_seen_at = ?,
                current_track_id = COALESCE(
                    ?,
                    current_track_id
                ),
                latest_vehicle_type = COALESCE(
                    ?,
                    latest_vehicle_type
                ),
                vehicle_type = COALESCE(
                    ?,
                    vehicle_type
                ),
                updated_at = ?
            WHERE vehicle_id = ?;
            """,
            (
                max(
                    0.0,
                    float(last_seen_seconds),
                ),
                now,
                current_track_id,
                vehicle_type,
                vehicle_type,
                now,
                int(vehicle_id),
            ),
        )

        if affected <= 0:
            return None

        return self.get_by_id(
            vehicle_id
        )

    # ========================================================
    # Delete
    # ========================================================

    def delete_vehicle(
        self,
        vehicle_id: int,
    ) -> bool:
        """
        Delete one vehicle and its appearances/events through cascading
        foreign keys.
        """

        affected = self._database.execute(
            """
            DELETE FROM vehicles
            WHERE vehicle_id = ?;
            """,
            (
                int(vehicle_id),
            ),
        )

        return affected > 0

    def delete_all(self) -> int:
        """
        Delete all vehicles.

        Appearance and gate-event rows are deleted by cascade.
        Recognition logs retain rows but their vehicle_id becomes NULL.
        """

        count = self.count_all()

        self._database.execute(
            "DELETE FROM vehicles;"
        )

        return count

    # ========================================================
    # Statistics
    # ========================================================

    def statistics(self) -> dict[str, Any]:
        return {
            "total_vehicles": self.count_all(),
            "vehicles_inside": self.count_inside(),
            "vehicles_outside": self.count_outside(),
            "total_appearances": int(
                self._database.scalar(
                    """
                    SELECT COUNT(*)
                    FROM vehicle_appearances;
                    """,
                    default=0,
                )
            ),
            "database": (
                self._database.status()
            ),
        }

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


vehicle_repository = VehicleRepository()
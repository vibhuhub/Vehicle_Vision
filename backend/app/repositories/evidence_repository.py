from __future__ import annotations

from typing import Any

from app.db.database import Database, database
from app.models.evidence import EvidenceCreate, EvidenceRecord


class EvidenceRepository:
    def __init__(self, db: Database | None = None) -> None:
        self._database = db if db is not None else database

    def initialize(self) -> dict[str, Any]:
        self._database.initialize()

        with self._database.transaction() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS evidence_records (
                    evidence_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id INTEGER NOT NULL,
                    vehicle_id INTEGER NOT NULL,
                    plate TEXT NOT NULL,
                    evidence_type TEXT NOT NULL
                        CHECK (
                            evidence_type IN (
                                'RAW_FRAME',
                                'ANNOTATED_FRAME',
                                'VEHICLE_CROP',
                                'PLATE_CROP'
                            )
                        ),
                    absolute_path TEXT NOT NULL UNIQUE,
                    relative_path TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    frame_id INTEGER,
                    source_timestamp REAL,
                    width INTEGER NOT NULL DEFAULT 0,
                    height INTEGER NOT NULL DEFAULT 0,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (event_id)
                        REFERENCES gate_events(event_id)
                        ON DELETE CASCADE,
                    FOREIGN KEY (vehicle_id)
                        REFERENCES vehicles(vehicle_id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_evidence_event
                    ON evidence_records(event_id);
                CREATE INDEX IF NOT EXISTS idx_evidence_vehicle
                    ON evidence_records(vehicle_id);
                CREATE INDEX IF NOT EXISTS idx_evidence_plate
                    ON evidence_records(plate);
                CREATE INDEX IF NOT EXISTS idx_evidence_type
                    ON evidence_records(evidence_type);
                """
            )

        return self.status()

    def insert(self, evidence: EvidenceCreate) -> EvidenceRecord:
        item = evidence.normalized()

        self._database.execute(
            """
            INSERT INTO evidence_records (
                event_id,
                vehicle_id,
                plate,
                evidence_type,
                absolute_path,
                relative_path,
                filename,
                media_type,
                frame_id,
                source_timestamp,
                width,
                height,
                size_bytes,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(absolute_path) DO UPDATE SET
                event_id = excluded.event_id,
                vehicle_id = excluded.vehicle_id,
                plate = excluded.plate,
                evidence_type = excluded.evidence_type,
                relative_path = excluded.relative_path,
                filename = excluded.filename,
                media_type = excluded.media_type,
                frame_id = excluded.frame_id,
                source_timestamp = excluded.source_timestamp,
                width = excluded.width,
                height = excluded.height,
                size_bytes = excluded.size_bytes,
                created_at = excluded.created_at;
            """,
            item.to_parameters(),
        )

        stored = self.get_by_path(item.absolute_path)
        if stored is None:
            raise RuntimeError("Evidence insert succeeded but record was not found.")
        return stored

    def get_by_id(self, evidence_id: int) -> EvidenceRecord | None:
        row = self._database.fetch_one(
            "SELECT * FROM evidence_records WHERE evidence_id = ?;",
            (int(evidence_id),),
        )
        return EvidenceRecord.from_row(row) if row is not None else None

    def get_by_path(self, absolute_path: str) -> EvidenceRecord | None:
        row = self._database.fetch_one(
            "SELECT * FROM evidence_records WHERE absolute_path = ?;",
            (str(absolute_path),),
        )
        return EvidenceRecord.from_row(row) if row is not None else None

    def list_all(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[EvidenceRecord]:
        rows = self._database.fetch_all(
            """
            SELECT *
            FROM evidence_records
            ORDER BY created_at DESC, evidence_id DESC
            LIMIT ? OFFSET ?;
            """,
            (max(1, int(limit)), max(0, int(offset))),
        )
        return [EvidenceRecord.from_row(row) for row in rows]

    def list_for_event(self, event_id: int) -> list[EvidenceRecord]:
        rows = self._database.fetch_all(
            """
            SELECT *
            FROM evidence_records
            WHERE event_id = ?
            ORDER BY evidence_id ASC;
            """,
            (int(event_id),),
        )
        return [EvidenceRecord.from_row(row) for row in rows]

    def list_for_vehicle(
        self,
        vehicle_id: int,
        *,
        limit: int = 100,
    ) -> list[EvidenceRecord]:
        rows = self._database.fetch_all(
            """
            SELECT *
            FROM evidence_records
            WHERE vehicle_id = ?
            ORDER BY created_at DESC
            LIMIT ?;
            """,
            (int(vehicle_id), max(1, int(limit))),
        )
        return [EvidenceRecord.from_row(row) for row in rows]

    def delete(self, evidence_id: int) -> bool:
        return self._database.execute(
            "DELETE FROM evidence_records WHERE evidence_id = ?;",
            (int(evidence_id),),
        ) > 0

    def delete_for_event(self, event_id: int) -> int:
        return self._database.execute(
            "DELETE FROM evidence_records WHERE event_id = ?;",
            (int(event_id),),
        )

    def count_all(self) -> int:
        return int(
            self._database.scalar(
                "SELECT COUNT(*) FROM evidence_records;",
                default=0,
            )
        )

    def status(self) -> dict[str, Any]:
        exists = bool(
            self._database.scalar(
                """
                SELECT COUNT(*)
                FROM sqlite_master
                WHERE type = 'table' AND name = 'evidence_records';
                """,
                default=0,
            )
        )
        return {
            "initialized": exists,
            "total_records": self.count_all() if exists else 0,
            "database": self._database.status(),
        }


evidence_repository = EvidenceRepository()

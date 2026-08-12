from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator, Iterable, Sequence

from app.core.config import settings


class Database:
    """
    Thread-safe SQLite database manager for VehicleVision.

    Responsibilities:
    - resolve and create the database path
    - open configured SQLite connections
    - initialize the database schema
    - provide transaction and query helpers
    - enable foreign keys and useful SQLite pragmas
    - expose database health and status information

    This class does not contain application-specific repository logic.
    Vehicle and event repositories will use this manager.
    """

    def __init__(
        self,
        database_path: str | Path | None = None,
        *,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._lock = threading.RLock()

        self._database_path = (
            Path(database_path)
            if database_path is not None
            else Path(
                settings.absolute_database_path
            )
        ).expanduser().resolve()

        self._timeout_seconds = max(
            1.0,
            float(timeout_seconds),
        )

        self._initialized = False
        self._last_error: str | None = None

    # ========================================================
    # Properties
    # ========================================================

    @property
    def database_path(self) -> Path:
        return self._database_path

    @property
    def initialized(self) -> bool:
        with self._lock:
            return self._initialized

    # ========================================================
    # Connection handling
    # ========================================================

    def connect(self) -> sqlite3.Connection:
        """
        Open and configure one SQLite connection.

        Each caller receives its own connection. This is safer for
        FastAPI and background worker threads than sharing one global
        SQLite connection.
        """

        self._database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        connection = sqlite3.connect(
            str(self._database_path),
            timeout=self._timeout_seconds,
            check_same_thread=False,
        )

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA foreign_keys = ON;"
        )
        connection.execute(
            "PRAGMA journal_mode = WAL;"
        )
        connection.execute(
            "PRAGMA synchronous = NORMAL;"
        )
        connection.execute(
            "PRAGMA busy_timeout = 30000;"
        )

        return connection

    @contextmanager
    def connection(
        self,
    ) -> Generator[sqlite3.Connection, None, None]:
        """
        Yield one configured SQLite connection and close it afterward.
        """

        connection = self.connect()

        try:
            yield connection

        finally:
            connection.close()

    @contextmanager
    def transaction(
        self,
    ) -> Generator[sqlite3.Connection, None, None]:
        """
        Yield one connection inside an explicit transaction.

        The transaction is committed when the block succeeds and rolled
        back when an exception occurs.
        """

        connection = self.connect()

        try:
            connection.execute("BEGIN;")

            yield connection

            connection.commit()

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

    # ========================================================
    # Schema initialization
    # ========================================================

    def initialize(self) -> dict[str, Any]:
        """
        Create the VehicleVision database schema when it does not exist.
        """

        with self._lock:
            try:
                self._database_path.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                with self.transaction() as connection:
                    self._create_schema(
                        connection
                    )

                self._initialized = True
                self._last_error = None

                return self.status()

            except Exception as exc:
                self._initialized = False
                self._last_error = str(exc)

                raise RuntimeError(
                    "Could not initialize VehicleVision database: "
                    f"{exc}"
                ) from exc

    def _create_schema(
        self,
        connection: sqlite3.Connection,
    ) -> None:
        """
        Create all base tables and indexes.

        The schema is intentionally created here so repositories can
        assume the required tables already exist.
        """

        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS vehicles (
                vehicle_id INTEGER PRIMARY KEY,
                plate TEXT NOT NULL UNIQUE,
                vehicle_type TEXT,
                current_status TEXT NOT NULL DEFAULT 'OUTSIDE'
                    CHECK (current_status IN ('INSIDE', 'OUTSIDE')),
                inside INTEGER NOT NULL DEFAULT 0
                    CHECK (inside IN (0, 1)),
                appearance_count INTEGER NOT NULL DEFAULT 0,
                visit_count INTEGER NOT NULL DEFAULT 0,
                completed_visit_count INTEGER NOT NULL DEFAULT 0,
                first_seen_seconds REAL NOT NULL DEFAULT 0.0,
                last_seen_seconds REAL NOT NULL DEFAULT 0.0,
                last_in_time REAL,
                last_out_time REAL,
                first_seen_at REAL NOT NULL,
                last_seen_at REAL NOT NULL,
                latest_vehicle_type TEXT,
                current_track_id INTEGER,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS vehicle_appearances (
                appearance_id INTEGER PRIMARY KEY AUTOINCREMENT,
                vehicle_id INTEGER NOT NULL,
                track_id INTEGER NOT NULL,
                vehicle_type TEXT,
                first_seen_seconds REAL NOT NULL DEFAULT 0.0,
                last_seen_seconds REAL NOT NULL DEFAULT 0.0,
                first_seen_at REAL NOT NULL,
                last_seen_at REAL NOT NULL,
                best_plate_confidence REAL NOT NULL DEFAULT 0.0,
                best_ocr_confidence REAL NOT NULL DEFAULT 0.0,
                best_consensus_confidence REAL NOT NULL DEFAULT 0.0,
                best_plate_crop_path TEXT,
                best_vehicle_crop_path TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,

                FOREIGN KEY (vehicle_id)
                    REFERENCES vehicles(vehicle_id)
                    ON DELETE CASCADE,

                UNIQUE(vehicle_id, track_id)
            );

            CREATE TABLE IF NOT EXISTS gate_events (
                event_id INTEGER PRIMARY KEY,
                vehicle_id INTEGER NOT NULL,
                plate TEXT NOT NULL,
                event_type TEXT NOT NULL
                    CHECK (event_type IN ('IN', 'OUT')),
                track_id INTEGER NOT NULL,
                vehicle_type TEXT,
                source_timestamp REAL NOT NULL DEFAULT 0.0,
                event_time_text TEXT,
                created_at REAL NOT NULL,
                frame_id INTEGER,
                frame_path TEXT,
                vehicle_crop_path TEXT,
                plate_crop_path TEXT,

                FOREIGN KEY (vehicle_id)
                    REFERENCES vehicles(vehicle_id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS recognition_logs (
                recognition_log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER NOT NULL,
                source_timestamp REAL NOT NULL DEFAULT 0.0,
                track_id INTEGER,
                vehicle_id INTEGER,
                vehicle_type TEXT,
                vehicle_confidence REAL NOT NULL DEFAULT 0.0,
                plate_detected INTEGER NOT NULL DEFAULT 0
                    CHECK (plate_detected IN (0, 1)),
                plate_confidence REAL NOT NULL DEFAULT 0.0,
                raw_ocr_text TEXT,
                recognized_text TEXT,
                ocr_confidence REAL NOT NULL DEFAULT 0.0,
                consensus_text TEXT,
                consensus_votes INTEGER NOT NULL DEFAULT 0,
                consensus_confidence REAL NOT NULL DEFAULT 0.0,
                valid_plate INTEGER NOT NULL DEFAULT 0
                    CHECK (valid_plate IN (0, 1)),
                recognition_complete INTEGER NOT NULL DEFAULT 0
                    CHECK (recognition_complete IN (0, 1)),
                rejection_reason TEXT,
                processing_time_ms REAL NOT NULL DEFAULT 0.0,
                created_at REAL NOT NULL,

                FOREIGN KEY (vehicle_id)
                    REFERENCES vehicles(vehicle_id)
                    ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_vehicles_plate
                ON vehicles(plate);

            CREATE INDEX IF NOT EXISTS idx_vehicles_inside
                ON vehicles(inside);

            CREATE INDEX IF NOT EXISTS idx_vehicles_last_seen
                ON vehicles(last_seen_seconds DESC);

            CREATE INDEX IF NOT EXISTS idx_appearances_vehicle
                ON vehicle_appearances(vehicle_id);

            CREATE INDEX IF NOT EXISTS idx_appearances_track
                ON vehicle_appearances(track_id);

            CREATE INDEX IF NOT EXISTS idx_gate_events_vehicle
                ON gate_events(vehicle_id);

            CREATE INDEX IF NOT EXISTS idx_gate_events_plate
                ON gate_events(plate);

            CREATE INDEX IF NOT EXISTS idx_gate_events_type
                ON gate_events(event_type);

            CREATE INDEX IF NOT EXISTS idx_gate_events_timestamp
                ON gate_events(source_timestamp DESC);

            CREATE INDEX IF NOT EXISTS idx_recognition_logs_frame
                ON recognition_logs(frame_id);

            CREATE INDEX IF NOT EXISTS idx_recognition_logs_track
                ON recognition_logs(track_id);

            CREATE INDEX IF NOT EXISTS idx_recognition_logs_vehicle
                ON recognition_logs(vehicle_id);

            CREATE INDEX IF NOT EXISTS idx_recognition_logs_timestamp
                ON recognition_logs(source_timestamp DESC);
            """
        )

    # ========================================================
    # Query helpers
    # ========================================================

    def execute(
        self,
        sql: str,
        parameters: Sequence[Any] = (),
    ) -> int:
        """
        Execute one modifying statement and return the affected row count.
        """

        with self.transaction() as connection:
            cursor = connection.execute(
                sql,
                parameters,
            )

            return cursor.rowcount

    def execute_many(
        self,
        sql: str,
        parameter_rows: Iterable[
            Sequence[Any]
        ],
    ) -> int:
        """
        Execute one modifying statement for multiple parameter rows.
        """

        rows = list(parameter_rows)

        if not rows:
            return 0

        with self.transaction() as connection:
            cursor = connection.executemany(
                sql,
                rows,
            )

            return cursor.rowcount

    def fetch_one(
        self,
        sql: str,
        parameters: Sequence[Any] = (),
    ) -> dict[str, Any] | None:
        """
        Execute one query and return the first row as a dictionary.
        """

        with self.connection() as connection:
            cursor = connection.execute(
                sql,
                parameters,
            )

            row = cursor.fetchone()

            return (
                dict(row)
                if row is not None
                else None
            )

    def fetch_all(
        self,
        sql: str,
        parameters: Sequence[Any] = (),
    ) -> list[dict[str, Any]]:
        """
        Execute one query and return all rows as dictionaries.
        """

        with self.connection() as connection:
            cursor = connection.execute(
                sql,
                parameters,
            )

            return [
                dict(row)
                for row in cursor.fetchall()
            ]

    def scalar(
        self,
        sql: str,
        parameters: Sequence[Any] = (),
        *,
        default: Any = None,
    ) -> Any:
        """
        Return the first column of the first result row.
        """

        with self.connection() as connection:
            cursor = connection.execute(
                sql,
                parameters,
            )

            row = cursor.fetchone()

            if row is None:
                return default

            return row[0]

    # ========================================================
    # Health and maintenance
    # ========================================================

    def ping(self) -> bool:
        """
        Verify that SQLite can open and query the database.
        """

        try:
            result = self.scalar(
                "SELECT 1;",
                default=0,
            )

            self._last_error = None

            return result == 1

        except Exception as exc:
            self._last_error = str(exc)

            return False

    def table_names(
        self,
    ) -> list[str]:
        rows = self.fetch_all(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
            ORDER BY name;
            """
        )

        return [
            str(row["name"])
            for row in rows
        ]

    def clear_all_data(self) -> None:
        """
        Remove all application data while preserving the schema.

        Use only for development reset operations.
        """

        with self.transaction() as connection:
            connection.execute(
                "DELETE FROM recognition_logs;"
            )
            connection.execute(
                "DELETE FROM gate_events;"
            )
            connection.execute(
                "DELETE FROM vehicle_appearances;"
            )
            connection.execute(
                "DELETE FROM vehicles;"
            )

            connection.execute(
                """
                DELETE FROM sqlite_sequence
                WHERE name IN (
                    'vehicle_appearances',
                    'recognition_logs'
                );
                """
            )

    def vacuum(self) -> None:
        """
        Rebuild and compact the SQLite database file.
        """

        with self.connection() as connection:
            connection.execute("VACUUM;")

    # ========================================================
    # Status
    # ========================================================

    def status(self) -> dict[str, Any]:
        file_exists = (
            self._database_path.is_file()
        )

        size_bytes = (
            self._database_path.stat().st_size
            if file_exists
            else 0
        )

        healthy = self.ping()

        table_names: list[str] = []

        if healthy:
            try:
                table_names = self.table_names()
            except Exception as exc:
                self._last_error = str(exc)

        return {
            "initialized": self._initialized,
            "healthy": healthy,
            "database_path": str(
                self._database_path
            ),
            "file_exists": file_exists,
            "size_bytes": size_bytes,
            "tables": table_names,
            "timeout_seconds": (
                self._timeout_seconds
            ),
            "last_error": self._last_error,
        }


database = Database()
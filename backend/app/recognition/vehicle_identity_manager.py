from __future__ import annotations

import re
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


VehicleEventType = Literal["IN", "OUT"]


@dataclass(frozen=True)
class VehicleGateEvent:
    """
    One confirmed gate event for a recognized vehicle.

    For a single shared entry/exit gate:

        First new appearance  -> IN
        Second new appearance -> OUT
        Third new appearance  -> IN
        Fourth new appearance -> OUT

    Repeated OCR results from the same track do not create
    duplicate events.
    """

    event_id: int
    vehicle_id: int

    plate: str
    event_type: VehicleEventType

    track_id: int
    vehicle_type: str | None

    source_timestamp: float
    created_at: float

    @property
    def event_time_text(self) -> str:
        return self.format_video_time(
            self.source_timestamp
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)

        result["event_time_text"] = (
            self.event_time_text
        )

        return result

    @staticmethod
    def format_video_time(
        seconds: float,
    ) -> str:
        total_seconds = max(
            0,
            int(seconds),
        )

        hours = total_seconds // 3600
        minutes = (
            total_seconds % 3600
        ) // 60
        remaining_seconds = (
            total_seconds % 60
        )

        if hours > 0:
            return (
                f"{hours:02d}:"
                f"{minutes:02d}:"
                f"{remaining_seconds:02d}"
            )

        return (
            f"{minutes:02d}:"
            f"{remaining_seconds:02d}"
        )


@dataclass
class VehicleIdentity:
    """
    Persistent identity for one physical vehicle.

    ByteTrack IDs are temporary appearance IDs.

    Example:

        Track 1  -> TN12X3196 -> IN
        Track 43 -> TN12X3196 -> OUT

    Both tracks belong to the same persistent vehicle identity.
    """

    vehicle_id: int
    plate: str

    first_seen_seconds: float
    last_seen_seconds: float

    first_seen_at: float
    last_seen_at: float

    appearance_count: int = 1

    current_track_id: int | None = None

    track_ids: list[int] = field(
        default_factory=list
    )

    vehicle_types: list[str] = field(
        default_factory=list
    )

    # True after an IN event.
    # False after an OUT event.
    inside: bool = False

    last_event: VehicleEventType | None = None

    last_in_time: float | None = None
    last_out_time: float | None = None

    events: list[VehicleGateEvent] = field(
        default_factory=list
    )

    active_in_camera: bool = True

    @property
    def previous_track_ids(
        self,
    ) -> list[int]:
        if self.current_track_id is None:
            return list(
                self.track_ids
            )

        return [
            track_id
            for track_id in self.track_ids
            if track_id
            != self.current_track_id
        ]

    @property
    def latest_vehicle_type(
        self,
    ) -> str | None:
        if not self.vehicle_types:
            return None

        return self.vehicle_types[-1]

    @property
    def visit_count(self) -> int:
        """
        Number of completed IN events.

        Each IN event begins one visit.
        """

        return sum(
            1
            for event in self.events
            if event.event_type == "IN"
        )

    @property
    def completed_visit_count(self) -> int:
        """
        Number of completed IN -> OUT cycles.
        """

        return min(
            sum(
                1
                for event in self.events
                if event.event_type == "IN"
            ),
            sum(
                1
                for event in self.events
                if event.event_type == "OUT"
            ),
        )

    @property
    def current_status(self) -> str:
        return (
            "INSIDE"
            if self.inside
            else "OUTSIDE"
        )

    @property
    def current_stay_duration_seconds(
        self,
    ) -> float | None:
        """
        Video-time duration since the most recent IN event.

        Returns None when the vehicle is outside.
        """

        if (
            not self.inside
            or self.last_in_time is None
        ):
            return None

        return max(
            0.0,
            self.last_seen_seconds
            - self.last_in_time,
        )

    @property
    def latest_completed_duration_seconds(
        self,
    ) -> float | None:
        """
        Duration of the latest completed IN -> OUT cycle.
        """

        if (
            self.last_in_time is None
            or self.last_out_time is None
            or self.last_out_time
            < self.last_in_time
        ):
            return None

        return max(
            0.0,
            self.last_out_time
            - self.last_in_time,
        )

    def add_track(
        self,
        *,
        track_id: int,
        source_timestamp: float,
        vehicle_type: str | None,
    ) -> bool:
        """
        Attach a ByteTrack appearance.

        Returns True only when this is a new track ID.
        """

        resolved_track_id = int(
            track_id
        )

        self.last_seen_seconds = float(
            source_timestamp
        )

        self.last_seen_at = time.time()

        self.active_in_camera = True

        if (
            vehicle_type
            and (
                not self.vehicle_types
                or self.vehicle_types[-1]
                != vehicle_type
            )
        ):
            self.vehicle_types.append(
                vehicle_type
            )

        if (
            resolved_track_id
            in self.track_ids
        ):
            self.current_track_id = (
                resolved_track_id
            )

            return False

        self.track_ids.append(
            resolved_track_id
        )

        self.current_track_id = (
            resolved_track_id
        )

        self.appearance_count += 1

        return True

    def append_event(
        self,
        event: VehicleGateEvent,
    ) -> None:
        self.events.append(
            event
        )

        self.last_event = (
            event.event_type
        )

        if event.event_type == "IN":
            self.inside = True
            self.last_in_time = (
                event.source_timestamp
            )

        else:
            self.inside = False
            self.last_out_time = (
                event.source_timestamp
            )

        self.last_seen_seconds = (
            event.source_timestamp
        )

        self.last_seen_at = (
            event.created_at
        )

    def mark_camera_inactive(
        self,
    ) -> None:
        """
        This only means the track is no longer visible.

        It does not create an OUT event.
        """

        self.active_in_camera = False

    def to_dict(
        self,
        *,
        include_events: bool = True,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "vehicle_id": self.vehicle_id,
            "plate": self.plate,
            "first_seen_seconds": round(
                self.first_seen_seconds,
                3,
            ),
            "last_seen_seconds": round(
                self.last_seen_seconds,
                3,
            ),
            "first_seen_at": (
                self.first_seen_at
            ),
            "last_seen_at": (
                self.last_seen_at
            ),
            "appearance_count": (
                self.appearance_count
            ),
            "current_track_id": (
                self.current_track_id
            ),
            "track_ids": list(
                self.track_ids
            ),
            "previous_track_ids": (
                self.previous_track_ids
            ),
            "vehicle_types": list(
                self.vehicle_types
            ),
            "latest_vehicle_type": (
                self.latest_vehicle_type
            ),
            "inside": self.inside,
            "current_status": (
                self.current_status
            ),
            "last_event": (
                self.last_event
            ),
            "last_in_time": (
                self.last_in_time
            ),
            "last_out_time": (
                self.last_out_time
            ),
            "visit_count": (
                self.visit_count
            ),
            "completed_visit_count": (
                self.completed_visit_count
            ),
            "current_stay_duration_seconds": (
                self.current_stay_duration_seconds
            ),
            "latest_completed_duration_seconds": (
                self.latest_completed_duration_seconds
            ),
            "active_in_camera": (
                self.active_in_camera
            ),
        }

        if include_events:
            result["events"] = [
                event.to_dict()
                for event in self.events
            ]

        return result


@dataclass(frozen=True)
class VehicleIdentityUpdate:
    """
    Result returned when a validated plate is linked to a track.
    """

    identity: VehicleIdentity

    new_identity: bool
    new_appearance: bool

    event_created: bool
    event: VehicleGateEvent | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "identity": (
                self.identity.to_dict()
            ),
            "new_identity": (
                self.new_identity
            ),
            "new_appearance": (
                self.new_appearance
            ),
            "event_created": (
                self.event_created
            ),
            "event": (
                self.event.to_dict()
                if self.event is not None
                else None
            ),
        }


class VehicleIdentityManager:
    """
    Persistent plate-based identity and single-gate IN/OUT manager.

    Logic:

        First new track for plate  -> IN
        Second new track           -> OUT
        Third new track            -> IN
        Fourth new track           -> OUT

    Repeated recognition from the same track creates no new event.

    A track disappearing does not create an OUT event.
    OUT is created only when the same validated plate appears under
    a new ByteTrack ID while the identity is currently marked inside.
    """

    def __init__(
        self,
        *,
        minimum_event_gap_seconds: float = 2.0,
    ) -> None:
        self._lock = threading.RLock()

        self._minimum_event_gap_seconds = max(
            0.0,
            float(
                minimum_event_gap_seconds
            ),
        )

        self._identities_by_plate: dict[
            str,
            VehicleIdentity,
        ] = {}

        self._plate_by_track_id: dict[
            int,
            str,
        ] = {}

        self._event_by_track_id: dict[
            int,
            VehicleGateEvent,
        ] = {}

        self._events: list[
            VehicleGateEvent
        ] = []

        self._next_vehicle_id = 1
        self._next_event_id = 1

        self._total_appearances = 0

        self._last_error: str | None = None

    # ========================================================
    # Main update
    # ========================================================

    def update(
        self,
        *,
        track_id: int,
        plate: str,
        source_timestamp: float,
        vehicle_type: str | None = None,
    ) -> VehicleIdentityUpdate:
        """
        Link a validated plate to one ByteTrack ID.

        A gate event is generated only for a new track ID.
        """

        with self._lock:
            cleaned_plate = self._clean_plate(
                plate
            )

            if not cleaned_plate:
                raise ValueError(
                    "A non-empty validated plate is required."
                )

            resolved_track_id = int(
                track_id
            )

            resolved_timestamp = float(
                source_timestamp
            )

            existing_track_plate = (
                self._plate_by_track_id.get(
                    resolved_track_id
                )
            )

            if (
                existing_track_plate is not None
                and existing_track_plate
                != cleaned_plate
            ):
                raise ValueError(
                    "Track ID is already linked to another plate: "
                    f"{resolved_track_id} -> "
                    f"{existing_track_plate}"
                )

            identity = (
                self._identities_by_plate.get(
                    cleaned_plate
                )
            )

            # ------------------------------------------------
            # First ever appearance of this plate
            # ------------------------------------------------

            if identity is None:
                now = time.time()

                identity = VehicleIdentity(
                    vehicle_id=(
                        self._next_vehicle_id
                    ),
                    plate=cleaned_plate,
                    first_seen_seconds=(
                        resolved_timestamp
                    ),
                    last_seen_seconds=(
                        resolved_timestamp
                    ),
                    first_seen_at=now,
                    last_seen_at=now,
                    appearance_count=1,
                    current_track_id=(
                        resolved_track_id
                    ),
                    track_ids=[
                        resolved_track_id
                    ],
                    vehicle_types=(
                        [vehicle_type]
                        if vehicle_type
                        else []
                    ),
                    inside=False,
                    last_event=None,
                    active_in_camera=True,
                )

                self._identities_by_plate[
                    cleaned_plate
                ] = identity

                self._plate_by_track_id[
                    resolved_track_id
                ] = cleaned_plate

                event = self._create_event(
                    identity=identity,
                    event_type="IN",
                    track_id=(
                        resolved_track_id
                    ),
                    source_timestamp=(
                        resolved_timestamp
                    ),
                    vehicle_type=vehicle_type,
                )

                self._event_by_track_id[
                    resolved_track_id
                ] = event

                self._next_vehicle_id += 1
                self._total_appearances += 1
                self._last_error = None

                return VehicleIdentityUpdate(
                    identity=identity,
                    new_identity=True,
                    new_appearance=True,
                    event_created=True,
                    event=event,
                )

            # ------------------------------------------------
            # Repeated processing of the same track
            # ------------------------------------------------

            if (
                resolved_track_id
                in identity.track_ids
            ):
                identity.add_track(
                    track_id=resolved_track_id,
                    source_timestamp=(
                        resolved_timestamp
                    ),
                    vehicle_type=vehicle_type,
                )

                self._plate_by_track_id[
                    resolved_track_id
                ] = cleaned_plate

                existing_event = (
                    self._event_by_track_id.get(
                        resolved_track_id
                    )
                )

                self._last_error = None

                return VehicleIdentityUpdate(
                    identity=identity,
                    new_identity=False,
                    new_appearance=False,
                    event_created=False,
                    event=existing_event,
                )

            # ------------------------------------------------
            # New track for an existing vehicle
            # ------------------------------------------------

            new_appearance = (
                identity.add_track(
                    track_id=resolved_track_id,
                    source_timestamp=(
                        resolved_timestamp
                    ),
                    vehicle_type=vehicle_type,
                )
            )

            self._plate_by_track_id[
                resolved_track_id
            ] = cleaned_plate

            if not new_appearance:
                return VehicleIdentityUpdate(
                    identity=identity,
                    new_identity=False,
                    new_appearance=False,
                    event_created=False,
                    event=None,
                )

            self._total_appearances += 1

            event_type: VehicleEventType = (
                "OUT"
                if identity.inside
                else "IN"
            )

            if not self._event_gap_is_valid(
                identity=identity,
                source_timestamp=(
                    resolved_timestamp
                ),
            ):
                self._last_error = (
                    "New track appeared too soon after "
                    "the previous gate event"
                )

                return VehicleIdentityUpdate(
                    identity=identity,
                    new_identity=False,
                    new_appearance=True,
                    event_created=False,
                    event=None,
                )

            event = self._create_event(
                identity=identity,
                event_type=event_type,
                track_id=resolved_track_id,
                source_timestamp=(
                    resolved_timestamp
                ),
                vehicle_type=vehicle_type,
            )

            self._event_by_track_id[
                resolved_track_id
            ] = event

            self._last_error = None

            return VehicleIdentityUpdate(
                identity=identity,
                new_identity=False,
                new_appearance=True,
                event_created=True,
                event=event,
            )

    # ========================================================
    # Event creation
    # ========================================================

    def _create_event(
        self,
        *,
        identity: VehicleIdentity,
        event_type: VehicleEventType,
        track_id: int,
        source_timestamp: float,
        vehicle_type: str | None,
    ) -> VehicleGateEvent:
        event = VehicleGateEvent(
            event_id=self._next_event_id,
            vehicle_id=(
                identity.vehicle_id
            ),
            plate=identity.plate,
            event_type=event_type,
            track_id=int(track_id),
            vehicle_type=vehicle_type,
            source_timestamp=float(
                source_timestamp
            ),
            created_at=time.time(),
        )

        identity.append_event(
            event
        )

        self._events.append(
            event
        )

        self._next_event_id += 1

        return event

    def _event_gap_is_valid(
        self,
        *,
        identity: VehicleIdentity,
        source_timestamp: float,
    ) -> bool:
        if not identity.events:
            return True

        previous_event = (
            identity.events[-1]
        )

        event_gap = (
            float(source_timestamp)
            - previous_event.source_timestamp
        )

        return (
            event_gap
            >= self._minimum_event_gap_seconds
        )

    # ========================================================
    # Track updates
    # ========================================================

    def update_track_seen(
        self,
        *,
        track_id: int,
        source_timestamp: float,
        vehicle_type: str | None = None,
    ) -> VehicleIdentity | None:
        """
        Update an already-linked visible track.

        No new IN or OUT event is created.
        """

        with self._lock:
            plate = (
                self._plate_by_track_id.get(
                    int(track_id)
                )
            )

            if plate is None:
                return None

            identity = (
                self._identities_by_plate.get(
                    plate
                )
            )

            if identity is None:
                return None

            identity.add_track(
                track_id=track_id,
                source_timestamp=(
                    source_timestamp
                ),
                vehicle_type=vehicle_type,
            )

            return identity

    def mark_track_inactive(
        self,
        track_id: int,
    ) -> VehicleIdentity | None:
        """
        Mark the track as no longer visible.

        This does not generate an OUT event.
        """

        with self._lock:
            plate = (
                self._plate_by_track_id.get(
                    int(track_id)
                )
            )

            if plate is None:
                return None

            identity = (
                self._identities_by_plate.get(
                    plate
                )
            )

            if identity is None:
                return None

            if (
                identity.current_track_id
                == int(track_id)
            ):
                identity.mark_camera_inactive()

            return identity

    # ========================================================
    # Lookups
    # ========================================================

    def get_by_plate(
        self,
        plate: str,
    ) -> VehicleIdentity | None:
        with self._lock:
            cleaned_plate = (
                self._clean_plate(
                    plate
                )
            )

            return (
                self._identities_by_plate.get(
                    cleaned_plate
                )
            )

    def get_by_track_id(
        self,
        track_id: int,
    ) -> VehicleIdentity | None:
        with self._lock:
            plate = (
                self._plate_by_track_id.get(
                    int(track_id)
                )
            )

            if plate is None:
                return None

            return (
                self._identities_by_plate.get(
                    plate
                )
            )

    def get_event_by_track_id(
        self,
        track_id: int,
    ) -> VehicleGateEvent | None:
        with self._lock:
            return (
                self._event_by_track_id.get(
                    int(track_id)
                )
            )

    def get_all(
        self,
    ) -> list[VehicleIdentity]:
        with self._lock:
            return list(
                self._identities_by_plate.values()
            )

    def get_inside_vehicles(
        self,
    ) -> list[VehicleIdentity]:
        with self._lock:
            return [
                identity
                for identity
                in self
                ._identities_by_plate
                .values()
                if identity.inside
            ]

    def get_outside_vehicles(
        self,
    ) -> list[VehicleIdentity]:
        with self._lock:
            return [
                identity
                for identity
                in self
                ._identities_by_plate
                .values()
                if not identity.inside
            ]

    def get_events(
        self,
    ) -> list[VehicleGateEvent]:
        with self._lock:
            return list(
                self._events
            )

    def get_in_events(
        self,
    ) -> list[VehicleGateEvent]:
        with self._lock:
            return [
                event
                for event in self._events
                if event.event_type == "IN"
            ]

    def get_out_events(
        self,
    ) -> list[VehicleGateEvent]:
        with self._lock:
            return [
                event
                for event in self._events
                if event.event_type == "OUT"
            ]

    # ========================================================
    # Reset and status
    # ========================================================

    def restore_from_records(
        self,
        *,
        vehicles: list[Any],
        events: list[Any],
        appearances_by_vehicle: dict[int, list[Any]] | None = None,
    ) -> None:
        """Restore persistent identities and counters from repository records."""

        appearances_by_vehicle = appearances_by_vehicle or {}

        with self._lock:
            self._identities_by_plate.clear()
            self._plate_by_track_id.clear()
            self._event_by_track_id.clear()
            self._events.clear()

            events_by_vehicle: dict[int, list[VehicleGateEvent]] = {}

            for record in sorted(events, key=lambda item: (item.source_timestamp, item.event_id)):
                event = VehicleGateEvent(
                    event_id=int(record.event_id),
                    vehicle_id=int(record.vehicle_id),
                    plate=self._clean_plate(record.plate),
                    event_type=str(record.event_type).upper(),
                    track_id=int(record.track_id),
                    vehicle_type=getattr(record, "vehicle_type", None),
                    source_timestamp=float(record.source_timestamp),
                    created_at=float(record.created_at),
                )
                self._events.append(event)
                self._event_by_track_id[event.track_id] = event
                self._plate_by_track_id[event.track_id] = event.plate
                events_by_vehicle.setdefault(event.vehicle_id, []).append(event)

            for record in vehicles:
                plate = self._clean_plate(record.plate)
                appearances = appearances_by_vehicle.get(int(record.vehicle_id), [])
                track_ids = [int(item.track_id) for item in appearances]

                if record.current_track_id is not None and int(record.current_track_id) not in track_ids:
                    track_ids.append(int(record.current_track_id))

                vehicle_types = [
                    str(item.vehicle_type)
                    for item in appearances
                    if getattr(item, "vehicle_type", None)
                ]

                if not vehicle_types and getattr(record, "latest_vehicle_type", None):
                    vehicle_types.append(str(record.latest_vehicle_type))

                identity = VehicleIdentity(
                    vehicle_id=int(record.vehicle_id),
                    plate=plate,
                    first_seen_seconds=float(record.first_seen_seconds),
                    last_seen_seconds=float(record.last_seen_seconds),
                    first_seen_at=float(record.first_seen_at),
                    last_seen_at=float(record.last_seen_at),
                    appearance_count=int(record.appearance_count),
                    current_track_id=(
                        int(record.current_track_id)
                        if record.current_track_id is not None
                        else None
                    ),
                    track_ids=track_ids,
                    vehicle_types=vehicle_types,
                    inside=bool(record.inside),
                    last_event=(
                        str(events_by_vehicle.get(int(record.vehicle_id), [])[-1].event_type)
                        if events_by_vehicle.get(int(record.vehicle_id))
                        else None
                    ),
                    last_in_time=(float(record.last_in_time) if record.last_in_time is not None else None),
                    last_out_time=(float(record.last_out_time) if record.last_out_time is not None else None),
                    events=list(events_by_vehicle.get(int(record.vehicle_id), [])),
                    active_in_camera=False,
                )

                self._identities_by_plate[plate] = identity

                for track_id in track_ids:
                    self._plate_by_track_id[track_id] = plate

            self._next_vehicle_id = max(
                [int(item.vehicle_id) for item in vehicles],
                default=0,
            ) + 1
            self._next_event_id = max(
                [int(item.event_id) for item in events],
                default=0,
            ) + 1
            self._total_appearances = sum(
                int(item.appearance_count)
                for item in vehicles
            )
            self._last_error = None

    def reset(self) -> None:
        with self._lock:
            self._identities_by_plate.clear()
            self._plate_by_track_id.clear()
            self._event_by_track_id.clear()
            self._events.clear()

            self._next_vehicle_id = 1
            self._next_event_id = 1

            self._total_appearances = 0
            self._last_error = None

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "unique_vehicles": len(
                    self._identities_by_plate
                ),
                "vehicles_inside": len(
                    self.get_inside_vehicles()
                ),
                "vehicles_outside": len(
                    self.get_outside_vehicles()
                ),
                "linked_tracks": len(
                    self._plate_by_track_id
                ),
                "total_appearances": (
                    self._total_appearances
                ),
                "total_events": len(
                    self._events
                ),
                "total_in_events": len(
                    self.get_in_events()
                ),
                "total_out_events": len(
                    self.get_out_events()
                ),
                "minimum_event_gap_seconds": (
                    self
                    ._minimum_event_gap_seconds
                ),
                "next_vehicle_id": (
                    self._next_vehicle_id
                ),
                "next_event_id": (
                    self._next_event_id
                ),
                "last_error": (
                    self._last_error
                ),
            }

    # ========================================================
    # Utility
    # ========================================================

    @staticmethod
    def _clean_plate(
        plate: str,
    ) -> str:
        return re.sub(
            r"[^A-Z0-9]",
            "",
            str(
                plate or ""
            ).upper(),
        )


vehicle_identity_manager = (
    VehicleIdentityManager()
)
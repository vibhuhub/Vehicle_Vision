from dataclasses import dataclass, field
from typing import Optional, Tuple
import time


@dataclass
class TrackedVehicle:

    track_id: int

    vehicle_type: str

    confidence: float

    bbox: Tuple[int, int, int, int]

    first_seen: float = field(default_factory=time.time)

    last_seen: float = field(default_factory=time.time)

    frame_count: int = 1

    plate_text: Optional[str] = None

    owner_name: Optional[str] = None

    access_status: str = "UNKNOWN"

    plate_confidence: float = 0.0

    ocr_confidence: float = 0.0

    snapshot_path: Optional[str] = None

    speed_kmph: Optional[float] = None

    direction: Optional[str] = None

    is_active: bool = True

    def update(self, bbox, confidence):

        self.bbox = bbox

        self.confidence = confidence

        self.last_seen = time.time()

        self.frame_count += 1

    @property
    def age(self):

        return time.time() - self.first_seen

    @property
    def missing_time(self):

        return time.time() - self.last_seen

    def to_dict(self):

        return {

            "track_id": self.track_id,

            "vehicle_type": self.vehicle_type,

            "confidence": self.confidence,

            "bbox": self.bbox,

            "plate": self.plate_text,

            "owner": self.owner_name,

            "access": self.access_status,

            "speed": self.speed_kmph,

            "direction": self.direction,

            "age": round(self.age,2),

            "frames": self.frame_count

        }
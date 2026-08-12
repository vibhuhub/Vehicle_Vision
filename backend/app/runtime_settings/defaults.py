from __future__ import annotations

from copy import deepcopy
from typing import Any


DEFAULT_RUNTIME_SETTINGS: dict[str, Any] = {
    "detection": {
        "vehicle_confidence": 0.40,
        "vehicle_iou": 0.50,
        "vehicle_image_size": 640,
        "minimum_vehicle_area": 20000,
        "require_confirmed_tracks": True,
        "reject_static_suspect_tracks": True,
    },
    "plate_detection": {
        "plate_confidence": 0.20,
        "plate_iou": 0.45,
        "plate_image_size": 960,
        "maximum_candidates_per_vehicle": 3,
    },
    "ocr": {
        "minimum_confidence": 0.10,
        "minimum_text_length": 3,
        "maximum_text_length": 15,
        "early_stop_confidence": 0.88,
        "early_stop_minimum_length": 8,
    },
    "recognition": {
        "recognition_interval_frames": 10,
        "maximum_attempts_per_track": 12,
        "minimum_consensus_votes": 2,
        "completion_consensus_confidence": 0.60,
        "completion_minimum_best_ocr_confidence": 0.35,
        "fuzzy_similarity_threshold": 0.78,
    },
    "tracking": {
        "tracker_config": "bytetrack.yaml",
        "track_exit_timeout_frames": 90,
        "confirmation_observations": 5,
        "suppress_unconfirmed_tracks": False,
        "suppress_static_tracks": False,
    },
    "roi": {
        "enabled": True,
        "draw_roi": True,
        "draw_roi_overlay": False,
        "use_roi_mask": True,
    },
    "evidence": {
        "enabled": True,
        "save_raw_frame": True,
        "save_annotated_frame": True,
        "save_vehicle_crop": True,
        "save_plate_crop": True,
        "image_extension": ".jpg",
        "jpeg_quality": 92,
    },
    "streaming": {
        "jpeg_quality": 80,
        "stream_fps_limit": 20.0,
        "snapshot_extension": ".jpg",
    },
    "playback": {
        "default_speed": 1.0,
        "pause_on_end": True,
        "restart_resets_recognition": True,
        "seek_resets_recognition": True,
    },
    "live_source": {
        "automatic_reconnect": True,
        "maximum_reconnect_attempts": 0,
        "initial_reconnect_delay_seconds": 1.0,
        "maximum_reconnect_delay_seconds": 15.0,
        "reconnect_backoff_multiplier": 1.8,
    },
}


def default_runtime_settings() -> dict[str, Any]:
    return deepcopy(DEFAULT_RUNTIME_SETTINGS)

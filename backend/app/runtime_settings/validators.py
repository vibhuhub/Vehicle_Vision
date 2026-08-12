from __future__ import annotations

from copy import deepcopy
from typing import Any

from app.runtime_settings.defaults import DEFAULT_RUNTIME_SETTINGS


class RuntimeSettingsValidationError(ValueError):
    pass


def _validate_unknown_keys(
    settings: dict[str, Any],
) -> None:
    unknown_categories = set(settings) - set(DEFAULT_RUNTIME_SETTINGS)
    if unknown_categories:
        raise RuntimeSettingsValidationError(
            f"Unsupported categories: {sorted(unknown_categories)}"
        )

    for category, values in settings.items():
        if not isinstance(values, dict):
            raise RuntimeSettingsValidationError(
                f"{category} must be an object."
            )

        unknown = set(values) - set(DEFAULT_RUNTIME_SETTINGS[category])
        if unknown:
            raise RuntimeSettingsValidationError(
                f"Unsupported {category} settings: {sorted(unknown)}"
            )


def _require_number(
    value: Any,
    path: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeSettingsValidationError(
            f"{path} must be numeric."
        )

    numeric = float(value)

    if minimum is not None and numeric < minimum:
        raise RuntimeSettingsValidationError(
            f"{path} must be at least {minimum}."
        )

    if maximum is not None and numeric > maximum:
        raise RuntimeSettingsValidationError(
            f"{path} must not exceed {maximum}."
        )


def _require_integer(
    value: Any,
    path: str,
    *,
    minimum: int = 1,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeSettingsValidationError(
            f"{path} must be an integer."
        )

    if value < minimum:
        raise RuntimeSettingsValidationError(
            f"{path} must be at least {minimum}."
        )


def validate_runtime_settings(
    settings: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(settings, dict):
        raise RuntimeSettingsValidationError(
            "Runtime settings must be an object."
        )

    _validate_unknown_keys(settings)

    merged = deepcopy(DEFAULT_RUNTIME_SETTINGS)

    for category, values in settings.items():
        merged[category].update(values)

    for category, key in [
        ("detection", "vehicle_confidence"),
        ("detection", "vehicle_iou"),
        ("plate_detection", "plate_confidence"),
        ("plate_detection", "plate_iou"),
        ("ocr", "minimum_confidence"),
        ("ocr", "early_stop_confidence"),
        ("recognition", "completion_consensus_confidence"),
        ("recognition", "completion_minimum_best_ocr_confidence"),
        ("recognition", "fuzzy_similarity_threshold"),
    ]:
        _require_number(
            merged[category][key],
            f"{category}.{key}",
            minimum=0.0,
            maximum=1.0,
        )

    for category, key in [
        ("detection", "vehicle_image_size"),
        ("detection", "minimum_vehicle_area"),
        ("plate_detection", "plate_image_size"),
        ("plate_detection", "maximum_candidates_per_vehicle"),
        ("ocr", "minimum_text_length"),
        ("ocr", "maximum_text_length"),
        ("ocr", "early_stop_minimum_length"),
        ("recognition", "recognition_interval_frames"),
        ("recognition", "maximum_attempts_per_track"),
        ("recognition", "minimum_consensus_votes"),
        ("tracking", "track_exit_timeout_frames"),
        ("tracking", "confirmation_observations"),
    ]:
        _require_integer(
            merged[category][key],
            f"{category}.{key}",
        )

    for category, key in [
        ("evidence", "jpeg_quality"),
        ("streaming", "jpeg_quality"),
    ]:
        _require_integer(
            merged[category][key],
            f"{category}.{key}",
        )
        if merged[category][key] > 100:
            raise RuntimeSettingsValidationError(
                f"{category}.{key} must not exceed 100."
            )

    boolean_fields = [
        ("detection", "require_confirmed_tracks"),
        ("detection", "reject_static_suspect_tracks"),
        ("tracking", "suppress_unconfirmed_tracks"),
        ("tracking", "suppress_static_tracks"),
        ("roi", "enabled"),
        ("roi", "draw_roi"),
        ("roi", "draw_roi_overlay"),
        ("roi", "use_roi_mask"),
        ("evidence", "enabled"),
        ("evidence", "save_raw_frame"),
        ("evidence", "save_annotated_frame"),
        ("evidence", "save_vehicle_crop"),
        ("evidence", "save_plate_crop"),
        ("playback", "pause_on_end"),
        ("playback", "restart_resets_recognition"),
        ("playback", "seek_resets_recognition"),
        ("live_source", "automatic_reconnect"),
    ]

    for category, key in boolean_fields:
        if not isinstance(merged[category][key], bool):
            raise RuntimeSettingsValidationError(
                f"{category}.{key} must be boolean."
            )

    if (
        merged["ocr"]["minimum_text_length"]
        > merged["ocr"]["maximum_text_length"]
    ):
        raise RuntimeSettingsValidationError(
            "OCR minimum length cannot exceed maximum length."
        )

    for category, key in [
        ("evidence", "image_extension"),
        ("streaming", "snapshot_extension"),
    ]:
        extension = str(merged[category][key]).lower()
        if extension not in {".jpg", ".jpeg", ".png", ".webp"}:
            raise RuntimeSettingsValidationError(
                f"{category}.{key} has an unsupported extension."
            )
        merged[category][key] = extension

    _require_number(
        merged["streaming"]["stream_fps_limit"],
        "streaming.stream_fps_limit",
        minimum=1.0,
        maximum=120.0,
    )

    _require_number(
        merged["playback"]["default_speed"],
        "playback.default_speed",
        minimum=0.05,
        maximum=16.0,
    )

    reconnect_attempts = merged[
        "live_source"
    ][
        "maximum_reconnect_attempts"
    ]

    _require_integer(
        reconnect_attempts,
        "live_source.maximum_reconnect_attempts",
        minimum=0,
    )

    for key in [
        "initial_reconnect_delay_seconds",
        "maximum_reconnect_delay_seconds",
        "reconnect_backoff_multiplier",
    ]:
        _require_number(
            merged["live_source"][key],
            f"live_source.{key}",
            minimum=0.1,
        )

    if (
        merged["live_source"]["maximum_reconnect_delay_seconds"]
        < merged["live_source"]["initial_reconnect_delay_seconds"]
    ):
        raise RuntimeSettingsValidationError(
            "Maximum reconnect delay cannot be lower than initial delay."
        )

    return merged

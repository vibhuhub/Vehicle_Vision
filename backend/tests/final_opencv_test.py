from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.recognition.recognition_manager import RecognitionManager
from app.vision.gate_roi import GateROI


# ============================================================
# PATHS
# ============================================================

BACKEND_DIRECTORY = Path(__file__).resolve().parents[1]

VIDEO_PATH = (
    BACKEND_DIRECTORY
    / "inputs"
    / "tvideo.mp4"
)

ROI_CONFIG_PATH = (
    BACKEND_DIRECTORY
    / "config"
    / "gate_roi.json"
)

OUTPUT_DIRECTORY = (
    BACKEND_DIRECTORY
    / "outputs"
    / "final_opencv_test"
)

SCREENSHOT_DIRECTORY = (
    OUTPUT_DIRECTORY
    / "screenshots"
)

OUTPUT_VIDEO_PATH = (
    OUTPUT_DIRECTORY
    / "final_recognition_output.mp4"
)

RECOGNITION_EVENT_CSV_PATH = (
    OUTPUT_DIRECTORY
    / "recognition_events.csv"
)

GATE_EVENT_CSV_PATH = (
    OUTPUT_DIRECTORY
    / "gate_events.csv"
)

TRACK_SUMMARY_CSV_PATH = (
    OUTPUT_DIRECTORY
    / "track_summary.csv"
)

VEHICLE_IDENTITY_CSV_PATH = (
    OUTPUT_DIRECTORY
    / "vehicle_identities.csv"
)


# ============================================================
# TEST SETTINGS
# ============================================================

WINDOW_NAME = "VehicleVision - Final OpenCV Test"

DISPLAY_WIDTH = 1280

SAVE_OUTPUT_VIDEO = True

SHOW_ROI_BOUNDARY = True
SHOW_ROI_OVERLAY = False
USE_ROI_MASK_FOR_AI = True

INITIAL_PLAYBACK_SPEED = 1.0
MINIMUM_PLAYBACK_SPEED = 0.25
MAXIMUM_PLAYBACK_SPEED = 4.0

RECOGNITION_INTERVAL_FRAMES = 10
MAXIMUM_ATTEMPTS_PER_TRACK = 12
MINIMUM_VEHICLE_AREA = 20_000

VEHICLE_GROWTH_RETRY_RATIO = 1.15

FUZZY_SIMILARITY_THRESHOLD = 0.78
MINIMUM_CONSENSUS_VOTES = 2
COMPLETION_CONSENSUS_CONFIDENCE = 0.60
COMPLETION_MINIMUM_OCR_CONFIDENCE = 0.35

SAVE_RECOGNITION_ATTEMPT_CROPS = True


# ============================================================
# GENERAL HELPERS
# ============================================================

def format_video_time(
    seconds: float | None,
) -> str:
    if seconds is None:
        return "--:--"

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


def resize_for_display(
    frame: np.ndarray,
    *,
    target_width: int,
) -> np.ndarray:
    height, width = frame.shape[:2]

    if width <= target_width:
        return frame.copy()

    scale = (
        target_width
        / float(width)
    )

    target_height = max(
        1,
        int(
            round(
                height * scale
            )
        ),
    )

    return cv2.resize(
        frame,
        (
            target_width,
            target_height,
        ),
        interpolation=cv2.INTER_AREA,
    )


def draw_text_panel(
    frame: np.ndarray,
    text: str,
    *,
    x: int,
    y: int,
    font_scale: float = 0.58,
    thickness: int = 1,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX

    text_size, baseline = (
        cv2.getTextSize(
            text,
            font,
            font_scale,
            thickness,
        )
    )

    text_width, text_height = (
        text_size
    )

    x = max(
        0,
        min(
            x,
            frame.shape[1] - 1,
        ),
    )

    y = max(
        text_height + 8,
        min(
            y,
            frame.shape[0] - 1,
        ),
    )

    right = min(
        frame.shape[1] - 1,
        x + text_width + 12,
    )

    top = max(
        0,
        y - text_height - 8,
    )

    bottom = min(
        frame.shape[0] - 1,
        y + baseline + 5,
    )

    cv2.rectangle(
        frame,
        (x, top),
        (right, bottom),
        (20, 20, 20),
        -1,
    )

    cv2.putText(
        frame,
        text,
        (
            x + 6,
            y,
        ),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def build_vehicle_label(
    *,
    manager: RecognitionManager,
    track_id: int,
) -> str:
    state = manager.get_track_state(
        track_id
    )

    if state is None:
        return (
            "PLATE: SCANNING... | "
            "STATUS: PENDING"
        )

    if (
        state.valid_plate
        and state.best_text
    ):
        parts = [
            f"PLATE: {state.best_text}",
        ]

        if state.vehicle_id is not None:
            parts.append(
                f"VEHICLE: {state.vehicle_id}"
            )

        if state.gate_event_type:
            event_time = (
                state.gate_event_time_text
                or format_video_time(
                    state.gate_event_time
                )
            )

            parts.append(
                f"{state.gate_event_type}: {event_time}"
            )

        if state.vehicle_status:
            parts.append(
                f"STATUS: {state.vehicle_status}"
            )

        if state.appearance_count > 0:
            parts.append(
                f"APPEARANCE: "
                f"{state.appearance_count}"
            )

        return " | ".join(parts)

    if state.consensus_text:
        return (
            f"PLATE: {state.consensus_text} | "
            f"CONSENSUS: {state.consensus_votes} | "
            f"ATTEMPTS: {state.attempts}"
        )

    if state.best_text:
        return (
            f"PLATE: {state.best_text} | "
            f"UNCONFIRMED | "
            f"ATTEMPTS: {state.attempts}"
        )

    return (
        "PLATE: SCANNING... | "
        f"ATTEMPTS: {state.attempts}"
    )


def draw_vehicle_labels(
    frame: np.ndarray,
    *,
    manager: RecognitionManager,
    result: Any,
) -> np.ndarray:
    output = frame

    for vehicle in (
        result.tracking_result.vehicles
    ):
        display_label = (
            build_vehicle_label(
                manager=manager,
                track_id=vehicle.track_id,
            )
        )

        label_x = max(
            0,
            vehicle.x1,
        )

        preferred_y = (
            vehicle.y2 + 40
        )

        if (
            preferred_y
            > output.shape[0] - 12
        ):
            label_y = max(
                26,
                vehicle.y1 - 12,
            )
        else:
            label_y = preferred_y

        draw_text_panel(
            output,
            display_label,
            x=label_x,
            y=label_y,
            font_scale=0.58,
            thickness=2,
        )

    return output


def draw_main_overlay(
    frame: np.ndarray,
    *,
    video_time: float,
    duration_seconds: float,
    frame_number: int,
    total_frames: int,
    processing_fps: float,
    processing_time_ms: float,
    paused: bool,
    playback_speed: float,
    current_vehicles: int,
    active_track_histories: int,
    unique_appearances: int,
    confirmed_tracks: int,
    unique_vehicles: int,
    vehicles_inside: int,
    total_in_events: int,
    total_out_events: int,
    roi_enabled: bool,
) -> np.ndarray:
    output = frame.copy()

    panel_height = 150

    overlay = output.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (
            output.shape[1],
            panel_height,
        ),
        (15, 15, 15),
        -1,
    )

    cv2.addWeighted(
        overlay,
        0.80,
        output,
        0.20,
        0,
        output,
    )

    state_text = (
        "PAUSED"
        if paused
        else "PLAYING"
    )

    roi_text = (
        "ON"
        if roi_enabled
        else "OFF"
    )

    line_1 = (
        f"VehicleVision Final Test | "
        f"{state_text} | "
        f"Video "
        f"{format_video_time(video_time)} / "
        f"{format_video_time(duration_seconds)}"
    )

    line_2 = (
        f"Frame {frame_number}/{total_frames} | "
        f"AI FPS {processing_fps:.2f} | "
        f"Processing {processing_time_ms:.1f} ms | "
        f"Playback {playback_speed:.2f}x | "
        f"Gate ROI {roi_text}"
    )

    line_3 = (
        f"Current {current_vehicles} | "
        f"Active tracks {active_track_histories} | "
        f"Appearances {unique_appearances} | "
        f"Confirmed {confirmed_tracks}"
    )

    line_4 = (
        f"Unique vehicles {unique_vehicles} | "
        f"Inside {vehicles_inside} | "
        f"IN {total_in_events} | "
        f"OUT {total_out_events}"
    )

    line_5 = (
        "SPACE Pause | N Next | "
        "R Restart | S Screenshot | "
        "+/- Speed | Q/Esc Quit"
    )

    cv2.putText(
        output,
        line_1,
        (20, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        output,
        line_2,
        (20, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.51,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        output,
        line_3,
        (20, 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.49,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        output,
        line_4,
        (20, 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.49,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        output,
        line_5,
        (20, 139),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    return output


def save_screenshot(
    frame: np.ndarray,
    *,
    frame_number: int,
) -> Path:
    SCREENSHOT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = (
        datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
    )

    output_path = (
        SCREENSHOT_DIRECTORY
        / (
            f"screenshot_{timestamp}_"
            f"frame_{frame_number:06d}.jpg"
        )
    )

    if not cv2.imwrite(
        str(output_path),
        frame,
    ):
        raise RuntimeError(
            "Could not save screenshot: "
            f"{output_path}"
        )

    return output_path


def create_video_writer(
    *,
    fps: float,
    width: int,
    height: int,
) -> cv2.VideoWriter | None:
    if not SAVE_OUTPUT_VIDEO:
        return None

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO_PATH),
        cv2.VideoWriter_fourcc(
            *"mp4v"
        ),
        fps,
        (
            width,
            height,
        ),
    )

    if not writer.isOpened():
        writer.release()

        print(
            "Warning: annotated output video "
            "could not be created."
        )

        return None

    return writer


# ============================================================
# CSV HELPERS
# ============================================================

def recognition_to_row(
    recognition: Any,
) -> dict[str, Any]:
    return {
        "track_id": recognition.track_id,
        "vehicle_id": recognition.vehicle_id,
        "vehicle_type": recognition.vehicle_type,
        "vehicle_status": recognition.vehicle_status or "",
        "appearance_count": recognition.appearance_count,
        "vehicle_confidence": recognition.vehicle_confidence,
        "vehicle_box": recognition.vehicle_box,
        "plate_detected": recognition.plate_detected,
        "plate_box": recognition.plate_box,
        "plate_detection_confidence": (
            recognition
            .plate_detection_confidence
        ),
        "raw_ocr_text": recognition.raw_ocr_text,
        "recognized_text": recognition.recognized_text,
        "ocr_confidence": recognition.ocr_confidence,
        "consensus_text": recognition.consensus_text,
        "consensus_votes": recognition.consensus_votes,
        "consensus_confidence": (
            recognition.consensus_confidence
        ),
        "valid_plate": recognition.valid_plate,
        "plate_pattern": recognition.plate_pattern or "",
        "state_code": recognition.state_code or "",
        "district_code": recognition.district_code or "",
        "rejection_reason": (
            recognition.rejection_reason or ""
        ),
        "gate_event_type": (
            recognition.gate_event_type or ""
        ),
        "gate_event_time": (
            recognition.gate_event_time
        ),
        "gate_event_time_text": (
            recognition.gate_event_time_text or ""
        ),
        "in_time": recognition.in_time,
        "in_time_text": (
            format_video_time(
                recognition.in_time
            )
        ),
        "out_time": recognition.out_time,
        "out_time_text": (
            format_video_time(
                recognition.out_time
            )
        ),
        "frame_id": recognition.frame_id,
        "source_timestamp": (
            recognition.source_timestamp
        ),
        "source_time_text": (
            format_video_time(
                recognition.source_timestamp
            )
        ),
        "recognition_attempts": (
            recognition.recognition_attempts
        ),
        "recognition_complete": (
            recognition.recognition_complete
        ),
        "processing_time_ms": (
            recognition.processing_time_ms
        ),
    }


def gate_event_to_row(
    event: Any,
) -> dict[str, Any]:
    return {
        "event_id": event.event_id,
        "vehicle_id": event.vehicle_id,
        "plate": event.plate,
        "event_type": event.event_type,
        "track_id": event.track_id,
        "vehicle_type": event.vehicle_type or "",
        "source_timestamp": (
            event.source_timestamp
        ),
        "event_time_text": (
            event.event_time_text
        ),
        "created_at": event.created_at,
    }


def save_rows_to_csv(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    if not rows:
        return

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(
        rows[0].keys()
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def save_track_summary(
    manager: RecognitionManager,
) -> None:
    rows: list[
        dict[str, Any]
    ] = []

    for state in sorted(
        manager.get_all_track_states(),
        key=lambda item: item.track_id,
    ):
        row = state.to_dict(
            include_crop=False,
            include_readings=True,
        )

        row["ocr_readings"] = str(
            row.get(
                "ocr_readings",
                [],
            )
        )

        rows.append(row)

    save_rows_to_csv(
        rows,
        TRACK_SUMMARY_CSV_PATH,
    )


def save_vehicle_identities(
    manager: RecognitionManager,
) -> None:
    rows: list[
        dict[str, Any]
    ] = []

    for identity in sorted(
        manager.get_all_vehicle_identities(),
        key=lambda item: item.vehicle_id,
    ):
        row = identity.to_dict(
            include_events=True
        )

        row["track_ids"] = str(
            row.get(
                "track_ids",
                [],
            )
        )

        row["previous_track_ids"] = str(
            row.get(
                "previous_track_ids",
                [],
            )
        )

        row["vehicle_types"] = str(
            row.get(
                "vehicle_types",
                [],
            )
        )

        row["events"] = str(
            row.get(
                "events",
                [],
            )
        )

        row["first_seen_time_text"] = (
            format_video_time(
                row.get(
                    "first_seen_seconds"
                )
            )
        )

        row["last_seen_time_text"] = (
            format_video_time(
                row.get(
                    "last_seen_seconds"
                )
            )
        )

        row["last_in_time_text"] = (
            format_video_time(
                row.get(
                    "last_in_time"
                )
            )
        )

        row["last_out_time_text"] = (
            format_video_time(
                row.get(
                    "last_out_time"
                )
            )
        )

        rows.append(row)

    save_rows_to_csv(
        rows,
        VEHICLE_IDENTITY_CSV_PATH,
    )


def save_gate_events(
    manager: RecognitionManager,
) -> None:
    rows = [
        gate_event_to_row(event)
        for event in manager.get_gate_events()
    ]

    save_rows_to_csv(
        rows,
        GATE_EVENT_CSV_PATH,
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    if not ROI_CONFIG_PATH.is_file():
        raise FileNotFoundError(
            "Gate ROI configuration was not found:\n"
            f"{ROI_CONFIG_PATH}\n\n"
            "Configure it first with:\n"
            "python -m tests.configure_gate_roi"
        )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    gate_roi = GateROI.load(
        ROI_CONFIG_PATH
    )

    capture = cv2.VideoCapture(
        str(VIDEO_PATH)
    )

    if not capture.isOpened():
        raise RuntimeError(
            "OpenCV could not open: "
            f"{VIDEO_PATH}"
        )

    source_fps = float(
        capture.get(
            cv2.CAP_PROP_FPS
        )
    )

    if source_fps <= 0:
        source_fps = 25.0

    total_frames = int(
        capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    source_width = int(
        capture.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    source_height = int(
        capture.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    duration_seconds = (
        total_frames / source_fps
        if total_frames > 0
        else 0.0
    )

    display_scale = min(
        1.0,
        DISPLAY_WIDTH
        / max(
            source_width,
            1,
        ),
    )

    display_width = max(
        1,
        int(
            round(
                source_width
                * display_scale
            )
        ),
    )

    display_height = max(
        1,
        int(
            round(
                source_height
                * display_scale
            )
        ),
    )

    output_writer = (
        create_video_writer(
            fps=source_fps,
            width=display_width,
            height=display_height,
        )
    )

    manager = RecognitionManager(
        recognition_interval_frames=(
            RECOGNITION_INTERVAL_FRAMES
        ),
        maximum_attempts_per_track=(
            MAXIMUM_ATTEMPTS_PER_TRACK
        ),
        minimum_vehicle_area=(
            MINIMUM_VEHICLE_AREA
        ),
        vehicle_growth_retry_ratio=(
            VEHICLE_GROWTH_RETRY_RATIO
        ),
        require_confirmed_tracks=True,
        reject_static_suspect_tracks=True,
        fuzzy_similarity_threshold=(
            FUZZY_SIMILARITY_THRESHOLD
        ),
        minimum_consensus_votes=(
            MINIMUM_CONSENSUS_VOTES
        ),
        completion_consensus_confidence=(
            COMPLETION_CONSENSUS_CONFIDENCE
        ),
        completion_minimum_best_ocr_confidence=(
            COMPLETION_MINIMUM_OCR_CONFIDENCE
        ),
        save_attempt_crops=(
            SAVE_RECOGNITION_ATTEMPT_CROPS
        ),
    )

    paused = False
    step_one_frame = False

    playback_speed = (
        INITIAL_PLAYBACK_SPEED
    )

    frame_number = 0

    last_display_frame: (
        np.ndarray | None
    ) = None

    recognition_rows: list[
        dict[str, Any]
    ] = []

    fps_window_started_at = (
        time.perf_counter()
    )

    fps_window_frames = 0
    measured_processing_fps = 0.0
    last_processing_time_ms = 0.0

    window_created = False

    print("=" * 76)
    print(
        "VEHICLEVISION FINAL OPENCV TEST"
    )
    print("=" * 76)
    print(f"Video: {VIDEO_PATH}")
    print(
        f"Resolution: "
        f"{source_width}x{source_height}"
    )
    print(f"FPS: {source_fps:.2f}")
    print(f"Frames: {total_frames}")
    print(
        f"Duration: "
        f"{format_video_time(duration_seconds)}"
    )
    print(
        f"Gate ROI points: "
        f"{len(gate_roi.points)}"
    )
    print("=" * 76)
    print("Controls")
    print("SPACE : Pause / resume")
    print("N     : Next frame while paused")
    print("R     : Restart and reset")
    print("S     : Save screenshot")
    print("+     : Increase playback speed")
    print("-     : Decrease playback speed")
    print("Q/ESC : Quit")
    print("=" * 76)

    try:
        print(
            "\nLoading vehicle, tracking, "
            "plate, OCR and identity pipeline..."
        )

        manager.initialize()

        print(
            "Recognition pipeline ready."
        )

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL,
        )

        window_created = True

        cv2.resizeWindow(
            WINDOW_NAME,
            display_width,
            display_height,
        )

        while True:
            process_new_frame = (
                not paused
                or step_one_frame
            )

            if process_new_frame:
                success, frame = (
                    capture.read()
                )

                if (
                    not success
                    or frame is None
                ):
                    print(
                        "\nEnd of video reached."
                    )
                    break

                frame_number += 1

                source_timestamp = (
                    frame_number
                    / source_fps
                )

                processing_started_at = (
                    time.perf_counter()
                )

                ai_frame = (
                    gate_roi.apply_mask(
                        frame
                    )
                    if USE_ROI_MASK_FOR_AI
                    else frame
                )

                result = manager.process(
                    ai_frame,
                    frame_id=frame_number,
                    source_timestamp=(
                        source_timestamp
                    ),
                )

                last_processing_time_ms = (
                    time.perf_counter()
                    - processing_started_at
                ) * 1000.0

                for recognition in (
                    result.recognitions
                ):
                    row = recognition_to_row(
                        recognition
                    )

                    recognition_rows.append(
                        row
                    )

                    event_text = ""

                    if (
                        recognition
                        .gate_event_type
                    ):
                        event_text = (
                            f" | Event: "
                            f"{recognition.gate_event_type} "
                            f"at "
                            f"{recognition.gate_event_time_text}"
                        )

                    identity_text = ""

                    if (
                        recognition.vehicle_id
                        is not None
                    ):
                        identity_text = (
                            f" | Vehicle ID: "
                            f"{recognition.vehicle_id}"
                            f" | Appearance: "
                            f"{recognition.appearance_count}"
                        )

                    print(
                        "\n"
                        f"Time "
                        f"{format_video_time(source_timestamp)} | "
                        f"Track "
                        f"{recognition.track_id} | "
                        f"{recognition.vehicle_type} | "
                        f"Vehicle "
                        f"{recognition.vehicle_confidence:.2f} | "
                        f"Plate detected: "
                        f"{recognition.plate_detected} | "
                        f"OCR: "
                        f"{recognition.recognized_text or '<NONE>'} | "
                        f"Consensus: "
                        f"{recognition.consensus_text or '<NONE>'} | "
                        f"Votes: "
                        f"{recognition.consensus_votes} | "
                        f"Valid: "
                        f"{recognition.valid_plate} | "
                        f"Attempt: "
                        f"{recognition.recognition_attempts}"
                        f"{identity_text}"
                        f"{event_text}"
                    )

                annotated = (
                    manager.draw_result(
                        frame,
                        result,
                    )
                )

                annotated = (
                    draw_vehicle_labels(
                        annotated,
                        manager=manager,
                        result=result,
                    )
                )

                if SHOW_ROI_BOUNDARY:
                    annotated = gate_roi.draw(
                        annotated,
                        show_overlay=(
                            SHOW_ROI_OVERLAY
                        ),
                    )

                display_frame = (
                    resize_for_display(
                        annotated,
                        target_width=(
                            DISPLAY_WIDTH
                        ),
                    )
                )

                manager_status = (
                    manager.status()
                )

                tracker_status = (
                    manager_status[
                        "vehicle_tracker"
                    ]
                )

                identity_status = (
                    manager_status[
                        "vehicle_identity_manager"
                    ]
                )

                current_vehicles = (
                    result
                    .tracked_vehicle_count
                )

                active_histories = int(
                    tracker_status.get(
                        "active_tracks",
                        0,
                    )
                )

                unique_appearances = int(
                    tracker_status.get(
                        "unique_appearances",
                        0,
                    )
                )

                confirmed_tracks = int(
                    tracker_status.get(
                        "confirmed_tracks",
                        0,
                    )
                )

                unique_vehicles = int(
                    identity_status.get(
                        "unique_vehicles",
                        0,
                    )
                )

                vehicles_inside = int(
                    identity_status.get(
                        "vehicles_inside",
                        0,
                    )
                )

                total_in_events = int(
                    identity_status.get(
                        "total_in_events",
                        0,
                    )
                )

                total_out_events = int(
                    identity_status.get(
                        "total_out_events",
                        0,
                    )
                )

                fps_window_frames += 1

                fps_elapsed = (
                    time.perf_counter()
                    - fps_window_started_at
                )

                if fps_elapsed >= 1.0:
                    measured_processing_fps = (
                        fps_window_frames
                        / fps_elapsed
                    )

                    fps_window_frames = 0

                    fps_window_started_at = (
                        time.perf_counter()
                    )

                last_display_frame = (
                    draw_main_overlay(
                        display_frame,
                        video_time=(
                            source_timestamp
                        ),
                        duration_seconds=(
                            duration_seconds
                        ),
                        frame_number=(
                            frame_number
                        ),
                        total_frames=(
                            total_frames
                        ),
                        processing_fps=(
                            measured_processing_fps
                        ),
                        processing_time_ms=(
                            last_processing_time_ms
                        ),
                        paused=paused,
                        playback_speed=(
                            playback_speed
                        ),
                        current_vehicles=(
                            current_vehicles
                        ),
                        active_track_histories=(
                            active_histories
                        ),
                        unique_appearances=(
                            unique_appearances
                        ),
                        confirmed_tracks=(
                            confirmed_tracks
                        ),
                        unique_vehicles=(
                            unique_vehicles
                        ),
                        vehicles_inside=(
                            vehicles_inside
                        ),
                        total_in_events=(
                            total_in_events
                        ),
                        total_out_events=(
                            total_out_events
                        ),
                        roi_enabled=(
                            USE_ROI_MASK_FOR_AI
                        ),
                    )
                )

                if output_writer is not None:
                    output_writer.write(
                        last_display_frame
                    )

                step_one_frame = False

            if last_display_frame is None:
                continue

            frame_to_show = (
                last_display_frame.copy()
            )

            if paused:
                draw_text_panel(
                    frame_to_show,
                    "PAUSED",
                    x=max(
                        0,
                        frame_to_show.shape[1]
                        - 125,
                    ),
                    y=30,
                    font_scale=0.70,
                    thickness=2,
                )

            cv2.imshow(
                WINDOW_NAME,
                frame_to_show,
            )

            normal_delay_ms = max(
                1,
                int(
                    1000.0
                    / source_fps
                    / playback_speed
                ),
            )

            key = cv2.waitKey(
                30
                if paused
                else normal_delay_ms
            ) & 0xFF

            if key in {
                ord("q"),
                ord("Q"),
                27,
            }:
                print(
                    "\nQuit requested."
                )
                break

            if key == ord(" "):
                paused = not paused

                print(
                    "\nPlayback "
                    + (
                        "paused."
                        if paused
                        else "resumed."
                    )
                )

            elif key in {
                ord("n"),
                ord("N"),
            }:
                if paused:
                    step_one_frame = True

            elif key in {
                ord("r"),
                ord("R"),
            }:
                print(
                    "\nRestarting video and "
                    "resetting all state..."
                )

                capture.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    0,
                )

                frame_number = 0

                recognition_rows.clear()

                manager.reset()

                last_display_frame = None

                fps_window_started_at = (
                    time.perf_counter()
                )

                fps_window_frames = 0
                measured_processing_fps = 0.0
                last_processing_time_ms = 0.0

                print(
                    "Restart complete."
                )

            elif key in {
                ord("s"),
                ord("S"),
            }:
                screenshot_path = (
                    save_screenshot(
                        frame_to_show,
                        frame_number=(
                            frame_number
                        ),
                    )
                )

                print(
                    "\nScreenshot saved: "
                    f"{screenshot_path}"
                )

            elif key in {
                ord("+"),
                ord("="),
            }:
                playback_speed = min(
                    MAXIMUM_PLAYBACK_SPEED,
                    playback_speed + 0.25,
                )

                print(
                    f"\nPlayback speed: "
                    f"{playback_speed:.2f}x"
                )

            elif key in {
                ord("-"),
                ord("_"),
            }:
                playback_speed = max(
                    MINIMUM_PLAYBACK_SPEED,
                    playback_speed - 0.25,
                )

                print(
                    f"\nPlayback speed: "
                    f"{playback_speed:.2f}x"
                )

        manager.finalize()

        save_rows_to_csv(
            recognition_rows,
            RECOGNITION_EVENT_CSV_PATH,
        )

        save_track_summary(
            manager
        )

        save_vehicle_identities(
            manager
        )

        save_gate_events(
            manager
        )

        final_status = (
            manager.status()
        )

        identity_status = (
            final_status[
                "vehicle_identity_manager"
            ]
        )

        print("\n" + "=" * 76)
        print("FINAL TEST SUMMARY")
        print("=" * 76)
        print(
            f"Frames processed: "
            f"{frame_number}"
        )
        print(
            f"Recognition states: "
            f"{len(manager.get_all_track_states())}"
        )
        print(
            f"Unique vehicles: "
            f"{identity_status['unique_vehicles']}"
        )
        print(
            f"Vehicles currently inside: "
            f"{identity_status['vehicles_inside']}"
        )
        print(
            f"Total IN events: "
            f"{identity_status['total_in_events']}"
        )
        print(
            f"Total OUT events: "
            f"{identity_status['total_out_events']}"
        )
        print(
            f"Total appearances: "
            f"{identity_status['total_appearances']}"
        )
        print(
            f"Recognition attempts logged: "
            f"{len(recognition_rows)}"
        )
        print(
            f"Gate ROI points: "
            f"{len(gate_roi.points)}"
        )
        print(
            f"Recognition CSV: "
            f"{RECOGNITION_EVENT_CSV_PATH}"
        )
        print(
            f"Gate events CSV: "
            f"{GATE_EVENT_CSV_PATH}"
        )
        print(
            f"Track summary CSV: "
            f"{TRACK_SUMMARY_CSV_PATH}"
        )
        print(
            f"Vehicle identity CSV: "
            f"{VEHICLE_IDENTITY_CSV_PATH}"
        )
        print(
            f"Screenshots: "
            f"{SCREENSHOT_DIRECTORY}"
        )
        print(f"Attempt crops: {final_status.get('attempt_crop_directory')}"
         )

        if output_writer is not None:
            print(
                f"Annotated video: "
                f"{OUTPUT_VIDEO_PATH}"
            )

        print("=" * 76)

    finally:
        capture.release()

        if output_writer is not None:
            output_writer.release()

        manager.shutdown()

        if window_created:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


if __name__ == "__main__":
    main()
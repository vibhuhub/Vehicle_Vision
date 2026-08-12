from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.vision.gate_roi import GateROI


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

PREVIEW_PATH = (
    BACKEND_DIRECTORY
    / "outputs"
    / "gate_roi_preview.jpg"
)

WINDOW_NAME = "Configure Gate ROI"

DISPLAY_WIDTH = 1280


class ROISelector:
    def __init__(
        self,
        original_frame: np.ndarray,
    ) -> None:
        self.original_frame = original_frame

        original_height, original_width = (
            original_frame.shape[:2]
        )

        self.original_width = original_width
        self.original_height = original_height

        self.scale = min(
            1.0,
            DISPLAY_WIDTH / original_width,
        )

        self.display_width = int(
            original_width * self.scale
        )

        self.display_height = int(
            original_height * self.scale
        )

        self.display_frame = cv2.resize(
            original_frame,
            (
                self.display_width,
                self.display_height,
            ),
            interpolation=cv2.INTER_AREA,
        )

        self.display_points: list[
            tuple[int, int]
        ] = []

    def mouse_callback(
        self,
        event: int,
        x: int,
        y: int,
        flags: int,
        parameter,
    ) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.display_points.append(
                (x, y)
            )

        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.display_points:
                self.display_points.pop()

    def original_points(
        self,
    ) -> list[tuple[int, int]]:
        return [
            (
                int(round(x / self.scale)),
                int(round(y / self.scale)),
            )
            for x, y in self.display_points
        ]

    def draw(self) -> np.ndarray:
        output = self.display_frame.copy()

        if self.display_points:
            points_array = np.asarray(
                self.display_points,
                dtype=np.int32,
            )

            if len(self.display_points) >= 3:
                overlay = output.copy()

                cv2.fillPoly(
                    overlay,
                    [points_array],
                    (255, 255, 255),
                )

                cv2.addWeighted(
                    overlay,
                    0.18,
                    output,
                    0.82,
                    0,
                    output,
                )

            if len(self.display_points) >= 2:
                cv2.polylines(
                    output,
                    [points_array],
                    False,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            for index, point in enumerate(
                self.display_points
            ):
                cv2.circle(
                    output,
                    point,
                    6,
                    (255, 255, 255),
                    -1,
                )

                cv2.putText(
                    output,
                    str(index + 1),
                    (
                        point[0] + 8,
                        point[1] - 8,
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        cv2.rectangle(
            output,
            (0, 0),
            (
                output.shape[1],
                78,
            ),
            (20, 20, 20),
            -1,
        )

        cv2.putText(
            output,
            "Left click: add point | Right click: undo | "
            "C: clear | S/Enter: save | Q/Esc: quit",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        cv2.putText(
            output,
            f"Points selected: {len(self.display_points)}",
            (15, 61),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        return output


def main() -> None:
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    capture = cv2.VideoCapture(
        str(VIDEO_PATH)
    )

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open video: {VIDEO_PATH}"
        )

    # Use a frame a few seconds into the video.
    capture.set(
        cv2.CAP_PROP_POS_MSEC,
        5000,
    )

    success, frame = capture.read()

    capture.release()

    if not success or frame is None:
        raise RuntimeError(
            "Could not read a frame for ROI selection."
        )

    selector = ROISelector(frame)

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL,
    )

    cv2.resizeWindow(
        WINDOW_NAME,
        selector.display_width,
        selector.display_height,
    )

    cv2.setMouseCallback(
        WINDOW_NAME,
        selector.mouse_callback,
    )

    print("=" * 70)
    print("GATE ROI CONFIGURATION")
    print("=" * 70)
    print("Left-click around the gate-driving area.")
    print("Do not include the house or noticeboard.")
    print("Select at least three points.")
    print("Press S or Enter to save.")
    print("=" * 70)

    try:
        while True:
            preview = selector.draw()

            cv2.imshow(
                WINDOW_NAME,
                preview,
            )

            key = cv2.waitKey(30) & 0xFF

            if key in {
                ord("q"),
                ord("Q"),
                27,
            }:
                print("ROI selection cancelled.")
                return

            if key in {
                ord("c"),
                ord("C"),
            }:
                selector.display_points.clear()

            if key in {
                ord("s"),
                ord("S"),
                13,
            }:
                points = selector.original_points()

                if len(points) < 3:
                    print(
                        "Select at least three points."
                    )
                    continue

                roi = GateROI(
                    points=points,
                    source_width=(
                        selector.original_width
                    ),
                    source_height=(
                        selector.original_height
                    ),
                )

                saved_path = roi.save(
                    ROI_CONFIG_PATH
                )

                preview_original = roi.draw(
                    frame,
                    show_overlay=True,
                )

                PREVIEW_PATH.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                cv2.imwrite(
                    str(PREVIEW_PATH),
                    preview_original,
                )

                print(
                    f"ROI saved: {saved_path}"
                )

                print(
                    f"Preview saved: {PREVIEW_PATH}"
                )

                break

    finally:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


if __name__ == "__main__":
    main()
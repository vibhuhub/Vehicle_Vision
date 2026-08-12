from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


class GateROI:
    """
    Polygon-based region of interest for one fixed camera.

    Coordinates are stored using the source video's original resolution.

    The ROI can:
    - mask everything outside the gate area
    - test whether a point is inside the gate
    - test whether a detection belongs to the gate
    - draw the gate boundary
    - save and load its configuration
    """

    def __init__(
        self,
        *,
        points: Iterable[tuple[int, int]] | None = None,
        source_width: int = 0,
        source_height: int = 0,
    ) -> None:
        self._points: list[tuple[int, int]] = [
            (int(x), int(y))
            for x, y in (points or [])
        ]

        self._source_width = max(0, int(source_width))
        self._source_height = max(0, int(source_height))

    # ========================================================
    # Properties
    # ========================================================

    @property
    def points(self) -> list[tuple[int, int]]:
        return list(self._points)

    @property
    def source_width(self) -> int:
        return self._source_width

    @property
    def source_height(self) -> int:
        return self._source_height

    @property
    def configured(self) -> bool:
        return len(self._points) >= 3

    # ========================================================
    # Configuration
    # ========================================================

    def set_points(
        self,
        points: Iterable[tuple[int, int]],
        *,
        source_width: int,
        source_height: int,
    ) -> None:
        converted_points = [
            (int(x), int(y))
            for x, y in points
        ]

        if len(converted_points) < 3:
            raise ValueError(
                "Gate ROI requires at least three points."
            )

        if source_width <= 0 or source_height <= 0:
            raise ValueError(
                "Source dimensions must be greater than zero."
            )

        self._points = converted_points
        self._source_width = int(source_width)
        self._source_height = int(source_height)

    def clear(self) -> None:
        self._points.clear()
        self._source_width = 0
        self._source_height = 0

    # ========================================================
    # Coordinate handling
    # ========================================================

    def scaled_points(
        self,
        *,
        width: int,
        height: int,
    ) -> np.ndarray:
        """
        Return ROI points scaled to the supplied frame dimensions.
        """

        if not self.configured:
            raise RuntimeError(
                "Gate ROI has not been configured."
            )

        if width <= 0 or height <= 0:
            raise ValueError(
                "Frame dimensions must be greater than zero."
            )

        source_width = max(self._source_width, 1)
        source_height = max(self._source_height, 1)

        scale_x = width / source_width
        scale_y = height / source_height

        points = [
            [
                int(round(x * scale_x)),
                int(round(y * scale_y)),
            ]
            for x, y in self._points
        ]

        return np.asarray(
            points,
            dtype=np.int32,
        )

    # ========================================================
    # Masking
    # ========================================================

    def create_mask(
        self,
        frame_shape: tuple[int, ...],
    ) -> np.ndarray:
        if not self.configured:
            raise RuntimeError(
                "Gate ROI has not been configured."
            )

        height, width = frame_shape[:2]

        mask = np.zeros(
            (height, width),
            dtype=np.uint8,
        )

        polygon = self.scaled_points(
            width=width,
            height=height,
        )

        cv2.fillPoly(
            mask,
            [polygon],
            255,
        )

        return mask

    def apply_mask(
        self,
        frame: np.ndarray,
    ) -> np.ndarray:
        """
        Return a copy where all pixels outside the gate ROI are black.
        """

        self._validate_frame(frame)

        if not self.configured:
            return frame.copy()

        mask = self.create_mask(frame.shape)

        return cv2.bitwise_and(
            frame,
            frame,
            mask=mask,
        )

    # ========================================================
    # Detection filtering
    # ========================================================

    def contains_point(
        self,
        point: tuple[int, int],
        *,
        frame_width: int,
        frame_height: int,
    ) -> bool:
        if not self.configured:
            return True

        polygon = self.scaled_points(
            width=frame_width,
            height=frame_height,
        )

        result = cv2.pointPolygonTest(
            polygon,
            (
                float(point[0]),
                float(point[1]),
            ),
            False,
        )

        return result >= 0

    def contains_box_bottom_center(
        self,
        box: tuple[int, int, int, int],
        *,
        frame_width: int,
        frame_height: int,
    ) -> bool:
        """
        Test a detection using its bottom-centre point.

        Bottom-centre is more reliable than box centre for vehicles
        because it represents where the vehicle touches the road.
        """

        x1, y1, x2, y2 = box

        bottom_center = (
            int((x1 + x2) / 2),
            int(y2),
        )

        return self.contains_point(
            bottom_center,
            frame_width=frame_width,
            frame_height=frame_height,
        )

    # ========================================================
    # Drawing
    # ========================================================

    def draw(
        self,
        frame: np.ndarray,
        *,
        show_overlay: bool = True,
        overlay_opacity: float = 0.14,
    ) -> np.ndarray:
        self._validate_frame(frame)

        output = frame.copy()

        if not self.configured:
            return output

        height, width = output.shape[:2]

        polygon = self.scaled_points(
            width=width,
            height=height,
        )

        if show_overlay:
            overlay = output.copy()

            cv2.fillPoly(
                overlay,
                [polygon],
                (255, 255, 255),
            )

            cv2.addWeighted(
                overlay,
                overlay_opacity,
                output,
                1.0 - overlay_opacity,
                0,
                output,
            )

        cv2.polylines(
            output,
            [polygon],
            True,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        for index, point in enumerate(polygon):
            x, y = point.tolist()

            cv2.circle(
                output,
                (x, y),
                5,
                (255, 255, 255),
                -1,
            )

            cv2.putText(
                output,
                str(index + 1),
                (x + 7, y - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        cv2.putText(
            output,
            "GATE ROI",
            tuple(polygon[0]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        return output

    # ========================================================
    # Save / load
    # ========================================================

    def save(
        self,
        path: str | Path,
    ) -> Path:
        if not self.configured:
            raise RuntimeError(
                "Cannot save an unconfigured Gate ROI."
            )

        output_path = Path(path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        data = {
            "source_width": self._source_width,
            "source_height": self._source_height,
            "points": [
                {"x": x, "y": y}
                for x, y in self._points
            ],
        }

        output_path.write_text(
            json.dumps(
                data,
                indent=2,
            ),
            encoding="utf-8",
        )

        return output_path

    @classmethod
    def load(
        cls,
        path: str | Path,
    ) -> "GateROI":
        input_path = Path(path)

        if not input_path.is_file():
            raise FileNotFoundError(
                f"Gate ROI file not found: {input_path}"
            )

        data: dict[str, Any] = json.loads(
            input_path.read_text(
                encoding="utf-8"
            )
        )

        raw_points = data.get("points", [])

        points = [
            (
                int(item["x"]),
                int(item["y"]),
            )
            for item in raw_points
        ]

        roi = cls()

        roi.set_points(
            points,
            source_width=int(
                data["source_width"]
            ),
            source_height=int(
                data["source_height"]
            ),
        )

        return roi

    @staticmethod
    def _validate_frame(
        frame: np.ndarray,
    ) -> None:
        if not isinstance(frame, np.ndarray):
            raise TypeError(
                "Frame must be a NumPy array."
            )

        if frame.size == 0:
            raise ValueError(
                "Frame cannot be empty."
            )

        if frame.ndim != 3:
            raise ValueError(
                "Expected a BGR colour frame."
            )
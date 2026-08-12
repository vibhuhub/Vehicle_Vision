from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class PlateCropQuality:
    """
    Quality measurements for one number-plate crop.
    """

    width: int
    height: int
    aspect_ratio: float

    sharpness: float
    brightness: float
    contrast: float

    valid_size: bool
    valid_aspect_ratio: bool

    @property
    def valid(self) -> bool:
        return (
            self.valid_size
            and self.valid_aspect_ratio
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "aspect_ratio": round(
                self.aspect_ratio,
                3,
            ),
            "sharpness": round(
                self.sharpness,
                2,
            ),
            "brightness": round(
                self.brightness,
                2,
            ),
            "contrast": round(
                self.contrast,
                2,
            ),
            "valid_size": self.valid_size,
            "valid_aspect_ratio": (
                self.valid_aspect_ratio
            ),
            "valid": self.valid,
        }


class PlateCropper:
    """
    Create safe and OCR-ready number-plate crops.

    Responsibilities:
    - crop detected number-plate regions
    - add safe horizontal and vertical padding
    - prevent first and last characters from being cut
    - optionally correct small rotations
    - optionally correct perspective distortion
    - resize crops for OCR
    - add borders around OCR input
    - create multiple OCR preprocessing variants
    - measure crop quality

    This module does not:
    - detect number plates
    - run OCR
    - validate registration formats
    """

    def __init__(
        self,
        *,
        padding_ratio_x: float = 0.12,
        padding_ratio_y: float = 0.18,

        minimum_width: int = 20,
        minimum_height: int = 8,

        maximum_padding_pixels: int = 40,

        minimum_aspect_ratio: float = 1.20,
        maximum_aspect_ratio: float = 10.0,

        ocr_target_height: int = 128,
        ocr_border_x: int = 18,
        ocr_border_y: int = 12,

        enable_rotation_correction: bool = False,
        maximum_rotation_degrees: float = 15.0,

        enable_perspective_correction: bool = False,
    ) -> None:
        if padding_ratio_x < 0:
            raise ValueError(
                "padding_ratio_x cannot be negative."
            )

        if padding_ratio_y < 0:
            raise ValueError(
                "padding_ratio_y cannot be negative."
            )

        if minimum_width <= 0:
            raise ValueError(
                "minimum_width must be greater than zero."
            )

        if minimum_height <= 0:
            raise ValueError(
                "minimum_height must be greater than zero."
            )

        if maximum_padding_pixels < 0:
            raise ValueError(
                "maximum_padding_pixels cannot be negative."
            )

        if minimum_aspect_ratio <= 0:
            raise ValueError(
                "minimum_aspect_ratio must be greater than zero."
            )

        if maximum_aspect_ratio < minimum_aspect_ratio:
            raise ValueError(
                "maximum_aspect_ratio must be greater than or "
                "equal to minimum_aspect_ratio."
            )

        if ocr_target_height <= 0:
            raise ValueError(
                "ocr_target_height must be greater than zero."
            )

        self._padding_ratio_x = float(
            padding_ratio_x
        )

        self._padding_ratio_y = float(
            padding_ratio_y
        )

        self._minimum_width = int(
            minimum_width
        )

        self._minimum_height = int(
            minimum_height
        )

        self._maximum_padding_pixels = int(
            maximum_padding_pixels
        )

        self._minimum_aspect_ratio = float(
            minimum_aspect_ratio
        )

        self._maximum_aspect_ratio = float(
            maximum_aspect_ratio
        )

        self._ocr_target_height = int(
            ocr_target_height
        )

        self._ocr_border_x = max(
            0,
            int(ocr_border_x),
        )

        self._ocr_border_y = max(
            0,
            int(ocr_border_y),
        )

        self._enable_rotation_correction = bool(
            enable_rotation_correction
        )

        self._maximum_rotation_degrees = max(
            0.0,
            float(maximum_rotation_degrees),
        )

        self._enable_perspective_correction = bool(
            enable_perspective_correction
        )

    # ========================================================
    # Main crop method
    # ========================================================

    def crop(
        self,
        image: np.ndarray,
        box: tuple[int, int, int, int],
    ) -> np.ndarray | None:
        """
        Crop a number plate with safe horizontal and vertical padding.
        """

        self._validate_image(image)

        image_height, image_width = (
            image.shape[:2]
        )

        x1, y1, x2, y2 = self._clamp_box(
            box,
            image_width=image_width,
            image_height=image_height,
        )

        if x2 <= x1 or y2 <= y1:
            return None

        box_width = x2 - x1
        box_height = y2 - y1

        padding_x = min(
            self._maximum_padding_pixels,
            int(
                round(
                    box_width
                    * self._padding_ratio_x
                )
            ),
        )

        padding_y = min(
            self._maximum_padding_pixels,
            int(
                round(
                    box_height
                    * self._padding_ratio_y
                )
            ),
        )

        padded_x1 = max(
            0,
            x1 - padding_x,
        )

        padded_y1 = max(
            0,
            y1 - padding_y,
        )

        padded_x2 = min(
            image_width,
            x2 + padding_x,
        )

        padded_y2 = min(
            image_height,
            y2 + padding_y,
        )

        crop = image[
            padded_y1:padded_y2,
            padded_x1:padded_x2,
        ]

        if crop.size == 0:
            return None

        crop = crop.copy()

        if not self._has_valid_dimensions(
            crop
        ):
            return None

        if self._enable_rotation_correction:
            try:
                crop = self.correct_rotation(
                    crop
                )
            except (
                cv2.error,
                TypeError,
                ValueError,
            ):
                # Rotation correction is optional.
                # Continue with the original crop.
                pass

        if (
            self._enable_perspective_correction
            and self._has_valid_dimensions(crop)
        ):
            try:
                corrected = (
                    self.correct_perspective_automatically(
                        crop
                    )
                )

                if corrected is not None:
                    crop = corrected

            except (
                cv2.error,
                TypeError,
                ValueError,
            ):
                # Perspective correction is optional.
                # Continue with the current crop.
                pass

        if not self._has_valid_dimensions(
            crop
        ):
            return None

        return crop

    # ========================================================
    # OCR preparation
    # ========================================================

    def resize_for_ocr(
        self,
        plate_crop: np.ndarray,
        *,
        target_height: int | None = None,
        add_border: bool = True,
    ) -> np.ndarray:
        """
        Resize the plate crop while preserving its aspect ratio.
        """

        self._validate_image(
            plate_crop
        )

        resolved_height = (
            self._ocr_target_height
            if target_height is None
            else int(target_height)
        )

        if resolved_height <= 0:
            raise ValueError(
                "target_height must be greater than zero."
            )

        height, width = (
            plate_crop.shape[:2]
        )

        if height <= 0 or width <= 0:
            raise ValueError(
                "Invalid plate dimensions."
            )

        scale = (
            resolved_height
            / float(height)
        )

        target_width = max(
            1,
            int(
                round(
                    width * scale
                )
            ),
        )

        enlarged = cv2.resize(
            plate_crop,
            (
                target_width,
                resolved_height,
            ),
            interpolation=cv2.INTER_CUBIC,
        )

        if not add_border:
            return enlarged

        border_value = (
            self._estimate_border_colour(
                enlarged
            )
        )

        return cv2.copyMakeBorder(
            enlarged,
            self._ocr_border_y,
            self._ocr_border_y,
            self._ocr_border_x,
            self._ocr_border_x,
            cv2.BORDER_CONSTANT,
            value=border_value,
        )

    def prepare_for_ocr(
        self,
        plate_crop: np.ndarray,
    ) -> np.ndarray:
        """
        Apply safe geometry correction and resize for OCR.
        """

        self._validate_image(
            plate_crop
        )

        corrected = plate_crop.copy()

        if self._enable_rotation_correction:
            try:
                corrected = (
                    self.correct_rotation(
                        corrected
                    )
                )
            except (
                cv2.error,
                TypeError,
                ValueError,
            ):
                pass

        if self._enable_perspective_correction:
            try:
                perspective_corrected = (
                    self.correct_perspective_automatically(
                        corrected
                    )
                )

                if (
                    perspective_corrected
                    is not None
                ):
                    corrected = (
                        perspective_corrected
                    )

            except (
                cv2.error,
                TypeError,
                ValueError,
            ):
                pass

        return self.resize_for_ocr(
            corrected,
            add_border=True,
        )

    def create_ocr_variants(
        self,
        image: np.ndarray,
    ) -> list[tuple[str, np.ndarray]]:
        """
        Create conservative ANPR variants.

        The raw crop is always retained. Automatic perspective/rotation
        correction is deliberately excluded here because a wrong contour
        can destroy otherwise readable CCTV characters.
        """
        self._validate_image(image)

        prepared = self.prepare_for_ocr(
            image,
        )

        gray = cv2.cvtColor(
            prepared,
            cv2.COLOR_BGR2GRAY,
        )

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        ).apply(gray)

        unsharp = cv2.addWeighted(
            clahe,
            1.55,
            cv2.GaussianBlur(
                clahe,
                (0, 0),
                1.0,
            ),
            -0.55,
            0,
        )

        otsu = cv2.threshold(
            clahe,
            0,
            255,
            cv2.THRESH_BINARY
            + cv2.THRESH_OTSU,
        )[1]

        adaptive = cv2.adaptiveThreshold(
            clahe,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            7,
        )

        # A second raw path with stronger aspect-preserving enlargement.
        height, width = image.shape[:2]
        target_height = max(
            self._ocr_target_height,
            height * 4,
        )
        scale = target_height / max(height, 1)
        enlarged = cv2.resize(
            image,
            (
                max(1, int(round(width * scale))),
                target_height,
            ),
            interpolation=cv2.INTER_CUBIC,
        )
        enlarged = cv2.copyMakeBorder(
            enlarged,
            self._ocr_border_y,
            self._ocr_border_y,
            self._ocr_border_x,
            self._ocr_border_x,
            cv2.BORDER_REPLICATE,
        )

        return [
            ("raw_enlarged", enlarged),
            ("prepared_colour", prepared),
            ("grayscale", gray),
            ("clahe", clahe),
            ("unsharp", unsharp),
            ("otsu", otsu),
            ("adaptive", adaptive),
        ]

    def correct_rotation(
        self,
        plate_crop: np.ndarray,
    ) -> np.ndarray:
        """
        Estimate a small plate rotation and straighten the crop.

        Handles different cv2.HoughLinesP array shapes safely.

        If no reliable line is found, or if OpenCV returns an
        unexpected format, the original crop is returned.
        """

        self._validate_image(
            plate_crop
        )

        try:
            gray = cv2.cvtColor(
                plate_crop,
                cv2.COLOR_BGR2GRAY,
            )

            blurred = cv2.GaussianBlur(
                gray,
                (3, 3),
                0,
            )

            edges = cv2.Canny(
                blurred,
                60,
                180,
            )

            lines = cv2.HoughLinesP(
                edges,
                rho=1,
                theta=np.pi / 180.0,
                threshold=25,
                minLineLength=max(
                    15,
                    plate_crop.shape[1] // 4,
                ),
                maxLineGap=12,
            )

            if lines is None:
                return plate_crop.copy()

            line_array = np.asarray(
                lines,
                dtype=np.float32,
            )

            if line_array.size < 4:
                return plate_crop.copy()

            # OpenCV may return:
            # (N, 1, 4)
            # (N, 4)
            # or another equivalent representation.
            line_values = line_array.reshape(
                -1,
                4,
            )

            candidate_angles: list[
                float
            ] = []

            for line in line_values:
                if len(line) != 4:
                    continue

                x1, y1, x2, y2 = (
                    float(value)
                    for value in line
                )

                dx = x2 - x1
                dy = y2 - y1

                if abs(dx) < 1e-6:
                    continue

                line_length = float(
                    np.hypot(
                        dx,
                        dy,
                    )
                )

                if line_length < 10:
                    continue

                angle = float(
                    np.degrees(
                        np.arctan2(
                            dy,
                            dx,
                        )
                    )
                )

                if (
                    abs(angle)
                    <= self
                    ._maximum_rotation_degrees
                ):
                    candidate_angles.append(
                        angle
                    )

            if not candidate_angles:
                return plate_crop.copy()

            median_angle = float(
                np.median(
                    candidate_angles
                )
            )

            if abs(median_angle) < 0.5:
                return plate_crop.copy()

            return self._rotate_image(
                plate_crop,
                -median_angle,
            )

        except (
            cv2.error,
            TypeError,
            ValueError,
        ):
            return plate_crop.copy()

    @staticmethod
    def _rotate_image(
        image: np.ndarray,
        angle_degrees: float,
    ) -> np.ndarray:
        height, width = (
            image.shape[:2]
        )

        centre = (
            width / 2.0,
            height / 2.0,
        )

        rotation_matrix = (
            cv2.getRotationMatrix2D(
                centre,
                angle_degrees,
                1.0,
            )
        )

        cosine = abs(
            rotation_matrix[0, 0]
        )

        sine = abs(
            rotation_matrix[0, 1]
        )

        new_width = int(
            height * sine
            + width * cosine
        )

        new_height = int(
            height * cosine
            + width * sine
        )

        rotation_matrix[0, 2] += (
            new_width / 2.0
            - centre[0]
        )

        rotation_matrix[1, 2] += (
            new_height / 2.0
            - centre[1]
        )

        border_colour = (
            PlateCropper
            ._estimate_border_colour(
                image
            )
        )

        return cv2.warpAffine(
            image,
            rotation_matrix,
            (
                new_width,
                new_height,
            ),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_colour,
        )

    # ========================================================
    # Perspective correction
    # ========================================================

    def correct_perspective(
        self,
        image: np.ndarray,
        points: np.ndarray,
    ) -> np.ndarray:
        """
        Correct perspective using four plate-corner points.
        """

        self._validate_image(
            image
        )

        points_array = np.asarray(
            points,
            dtype=np.float32,
        )

        if points_array.shape != (4, 2):
            raise ValueError(
                "Perspective correction requires "
                "exactly four 2D points."
            )

        ordered = self._order_points(
            points_array
        )

        (
            top_left,
            top_right,
            bottom_right,
            bottom_left,
        ) = ordered

        width_top = np.linalg.norm(
            top_right - top_left
        )

        width_bottom = np.linalg.norm(
            bottom_right - bottom_left
        )

        output_width = max(
            1,
            int(
                round(
                    max(
                        width_top,
                        width_bottom,
                    )
                )
            ),
        )

        height_left = np.linalg.norm(
            bottom_left - top_left
        )

        height_right = np.linalg.norm(
            bottom_right - top_right
        )

        output_height = max(
            1,
            int(
                round(
                    max(
                        height_left,
                        height_right,
                    )
                )
            ),
        )

        destination = np.array(
            [
                [0, 0],
                [
                    output_width - 1,
                    0,
                ],
                [
                    output_width - 1,
                    output_height - 1,
                ],
                [
                    0,
                    output_height - 1,
                ],
            ],
            dtype=np.float32,
        )

        transform = (
            cv2.getPerspectiveTransform(
                ordered,
                destination,
            )
        )

        return cv2.warpPerspective(
            image,
            transform,
            (
                output_width,
                output_height,
            ),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def correct_perspective_automatically(
        self,
        plate_crop: np.ndarray,
    ) -> np.ndarray | None:
        """
        Attempt automatic four-corner plate correction.

        Returns None when no reliable plate contour is found.
        """

        self._validate_image(
            plate_crop
        )

        try:
            height, width = (
                plate_crop.shape[:2]
            )

            if width < 30 or height < 12:
                return None

            gray = cv2.cvtColor(
                plate_crop,
                cv2.COLOR_BGR2GRAY,
            )

            blurred = cv2.GaussianBlur(
                gray,
                (5, 5),
                0,
            )

            edges = cv2.Canny(
                blurred,
                40,
                150,
            )

            kernel = (
                cv2.getStructuringElement(
                    cv2.MORPH_RECT,
                    (5, 3),
                )
            )

            closed = cv2.morphologyEx(
                edges,
                cv2.MORPH_CLOSE,
                kernel,
                iterations=1,
            )

            contours, _ = cv2.findContours(
                closed,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )

            if not contours:
                return None

            image_area = float(
                width * height
            )

            candidates: list[
                tuple[
                    float,
                    np.ndarray,
                ]
            ] = []

            for contour in contours:
                contour_area = float(
                    cv2.contourArea(
                        contour
                    )
                )

                if contour_area <= 0:
                    continue

                area_ratio = (
                    contour_area
                    / max(
                        image_area,
                        1.0,
                    )
                )

                if not (
                    0.20
                    <= area_ratio
                    <= 0.98
                ):
                    continue

                perimeter = cv2.arcLength(
                    contour,
                    True,
                )

                approximated = (
                    cv2.approxPolyDP(
                        contour,
                        0.025 * perimeter,
                        True,
                    )
                )

                if len(approximated) != 4:
                    continue

                points = (
                    approximated
                    .reshape(4, 2)
                    .astype(
                        np.float32
                    )
                )

                rect = cv2.minAreaRect(
                    contour
                )

                rect_width, rect_height = (
                    rect[1]
                )

                if (
                    rect_width <= 0
                    or rect_height <= 0
                ):
                    continue

                aspect_ratio = max(
                    rect_width,
                    rect_height,
                ) / max(
                    min(
                        rect_width,
                        rect_height,
                    ),
                    1.0,
                )

                if not (
                    self._minimum_aspect_ratio
                    <= aspect_ratio
                    <= self._maximum_aspect_ratio
                ):
                    continue

                score = (
                    area_ratio * 0.65
                    + min(
                        aspect_ratio / 5.0,
                        1.0,
                    ) * 0.35
                )

                candidates.append(
                    (
                        score,
                        points,
                    )
                )

            if not candidates:
                return None

            candidates.sort(
                key=lambda item: item[0],
                reverse=True,
            )

            best_points = (
                candidates[0][1]
            )

            corrected = (
                self.correct_perspective(
                    plate_crop,
                    best_points,
                )
            )

            if not self._has_valid_dimensions(
                corrected
            ):
                return None

            corrected_quality = (
                self.measure_quality(
                    corrected
                )
            )

            original_quality = (
                self.measure_quality(
                    plate_crop
                )
            )

            if (
                corrected_quality.sharpness
                < original_quality.sharpness
                * 0.45
            ):
                return None

            if not corrected_quality.valid:
                return None

            return corrected

        except (
            cv2.error,
            TypeError,
            ValueError,
        ):
            return None

    @staticmethod
    def _order_points(
        points: np.ndarray,
    ) -> np.ndarray:
        ordered = np.zeros(
            (4, 2),
            dtype=np.float32,
        )

        coordinate_sum = (
            points.sum(
                axis=1
            )
        )

        coordinate_difference = (
            np.diff(
                points,
                axis=1,
            ).reshape(-1)
        )

        ordered[0] = points[
            np.argmin(
                coordinate_sum
            )
        ]

        ordered[2] = points[
            np.argmax(
                coordinate_sum
            )
        ]

        ordered[1] = points[
            np.argmin(
                coordinate_difference
            )
        ]

        ordered[3] = points[
            np.argmax(
                coordinate_difference
            )
        ]

        return ordered

    # ========================================================
    # Quality measurement
    # ========================================================

    def measure_quality(
        self,
        plate_crop: np.ndarray,
    ) -> PlateCropQuality:
        self._validate_image(
            plate_crop
        )

        height, width = (
            plate_crop.shape[:2]
        )

        aspect_ratio = (
            width
            / max(height, 1)
        )

        gray = cv2.cvtColor(
            plate_crop,
            cv2.COLOR_BGR2GRAY,
        )

        sharpness = float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F,
            ).var()
        )

        brightness = float(
            np.mean(gray)
        )

        contrast = float(
            np.std(gray)
        )

        valid_size = (
            width >= self._minimum_width
            and height
            >= self._minimum_height
        )

        valid_aspect_ratio = (
            self._minimum_aspect_ratio
            <= aspect_ratio
            <= self._maximum_aspect_ratio
        )

        return PlateCropQuality(
            width=width,
            height=height,
            aspect_ratio=aspect_ratio,
            sharpness=sharpness,
            brightness=brightness,
            contrast=contrast,
            valid_size=valid_size,
            valid_aspect_ratio=(
                valid_aspect_ratio
            ),
        )

    def calculate_quality_score(
        self,
        plate_crop: np.ndarray,
    ) -> float:
        """
        Return a normalized crop-quality score.
        """

        quality = self.measure_quality(
            plate_crop
        )

        if not quality.valid:
            return 0.0

        sharpness_score = min(
            quality.sharpness / 300.0,
            1.0,
        )

        contrast_score = min(
            quality.contrast / 70.0,
            1.0,
        )

        brightness_score = max(
            0.0,
            1.0
            - abs(
                quality.brightness
                - 145.0
            )
            / 145.0,
        )

        target_aspect_ratio = 4.0

        aspect_score = max(
            0.0,
            1.0
            - abs(
                quality.aspect_ratio
                - target_aspect_ratio
            )
            / target_aspect_ratio,
        )

        size_score = min(
            quality.height
            / float(
                self._ocr_target_height
            ),
            1.0,
        )

        return float(
            sharpness_score * 0.35
            + contrast_score * 0.20
            + brightness_score * 0.15
            + aspect_score * 0.15
            + size_score * 0.15
        )

    # ========================================================
    # Utility
    # ========================================================

    def _has_valid_dimensions(
        self,
        image: np.ndarray,
    ) -> bool:
        if image.size == 0:
            return False

        height, width = (
            image.shape[:2]
        )

        return (
            width >= self._minimum_width
            and height >= self._minimum_height
        )

    @staticmethod
    def _estimate_border_colour(
        image: np.ndarray,
    ) -> tuple[int, int, int]:
        """
        Estimate a suitable light or dark border colour.
        """

        if image.ndim == 2:
            mean_value = int(
                np.mean(image)
            )

            value = (
                255
                if mean_value >= 100
                else 0
            )

            return (
                value,
                value,
                value,
            )

        mean_channels = np.mean(
            image,
            axis=(0, 1),
        )

        mean_brightness = float(
            np.mean(
                mean_channels
            )
        )

        if mean_brightness >= 100:
            return (
                255,
                255,
                255,
            )

        return (
            0,
            0,
            0,
        )

    @staticmethod
    def _clamp_box(
        box: tuple[int, int, int, int],
        *,
        image_width: int,
        image_height: int,
    ) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = box

        x1 = max(
            0,
            min(
                int(round(x1)),
                image_width - 1,
            ),
        )

        y1 = max(
            0,
            min(
                int(round(y1)),
                image_height - 1,
            ),
        )

        x2 = max(
            0,
            min(
                int(round(x2)),
                image_width,
            ),
        )

        y2 = max(
            0,
            min(
                int(round(y2)),
                image_height,
            ),
        )

        return (
            x1,
            y1,
            x2,
            y2,
        )

    @staticmethod
    def _validate_image(
        image: np.ndarray,
    ) -> None:
        if not isinstance(
            image,
            np.ndarray,
        ):
            raise TypeError(
                "Image must be a NumPy array."
            )

        if image.size == 0:
            raise ValueError(
                "Image cannot be empty."
            )

        if image.ndim != 3:
            raise ValueError(
                "Expected a BGR colour image."
            )

        if image.shape[2] != 3:
            raise ValueError(
                "Expected a three-channel "
                "BGR image."
            )

    def status(self) -> dict[str, Any]:
        return {
            "padding_ratio_x": (
                self._padding_ratio_x
            ),
            "padding_ratio_y": (
                self._padding_ratio_y
            ),
            "minimum_width": (
                self._minimum_width
            ),
            "minimum_height": (
                self._minimum_height
            ),
            "maximum_padding_pixels": (
                self._maximum_padding_pixels
            ),
            "aspect_ratio_range": [
                self._minimum_aspect_ratio,
                self._maximum_aspect_ratio,
            ],
            "ocr_target_height": (
                self._ocr_target_height
            ),
            "ocr_border_x": (
                self._ocr_border_x
            ),
            "ocr_border_y": (
                self._ocr_border_y
            ),
            "rotation_correction": (
                self._enable_rotation_correction
            ),
            "maximum_rotation_degrees": (
                self._maximum_rotation_degrees
            ),
            "perspective_correction": (
                self._enable_perspective_correction
            ),
        }


plate_cropper = PlateCropper()
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


class ImageWriter:
    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

    def __init__(
        self,
        *,
        jpeg_quality: int = 92,
        png_compression: int = 3,
        webp_quality: int = 92,
    ) -> None:
        self.jpeg_quality = max(1, min(int(jpeg_quality), 100))
        self.png_compression = max(0, min(int(png_compression), 9))
        self.webp_quality = max(1, min(int(webp_quality), 100))

    def write(self, path: str | Path, image: np.ndarray) -> dict[str, Any]:
        destination = Path(path).resolve()

        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Evidence image is empty.")

        extension = destination.suffix.lower()
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported evidence extension: {extension}")

        destination.parent.mkdir(parents=True, exist_ok=True)

        parameters: list[int] = []
        if extension in {".jpg", ".jpeg"}:
            parameters = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        elif extension == ".png":
            parameters = [cv2.IMWRITE_PNG_COMPRESSION, self.png_compression]
        elif extension == ".webp":
            parameters = [cv2.IMWRITE_WEBP_QUALITY, self.webp_quality]

        if not cv2.imwrite(str(destination), image, parameters):
            raise RuntimeError(f"OpenCV could not save: {destination}")

        height, width = image.shape[:2]
        return {
            "path": str(destination),
            "filename": destination.name,
            "extension": extension,
            "size_bytes": destination.stat().st_size,
            "width": int(width),
            "height": int(height),
        }


image_writer = ImageWriter()

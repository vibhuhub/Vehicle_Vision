from app.roi.roi_models import ROIPoint


def scale_points(points: list[ROIPoint], *, from_width: int, from_height: int, to_width: int, to_height: int) -> list[ROIPoint]:
    if min(from_width, from_height, to_width, to_height) <= 0:
        raise ValueError("ROI dimensions must be positive.")
    sx, sy = to_width / from_width, to_height / from_height
    return [ROIPoint(x=round(p.x * sx, 3), y=round(p.y * sy, 3)) for p in points]

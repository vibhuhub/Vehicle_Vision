from __future__ import annotations

from collections.abc import Sequence
from app.roi.roi_models import ROIPoint


def _orientation(a: ROIPoint, b: ROIPoint, c: ROIPoint) -> float:
    return (b.y - a.y) * (c.x - b.x) - (b.x - a.x) * (c.y - b.y)


def _on_segment(a: ROIPoint, b: ROIPoint, c: ROIPoint) -> bool:
    return min(a.x, c.x) <= b.x <= max(a.x, c.x) and min(a.y, c.y) <= b.y <= max(a.y, c.y)


def _intersects(p1: ROIPoint, q1: ROIPoint, p2: ROIPoint, q2: ROIPoint) -> bool:
    o1, o2 = _orientation(p1, q1, p2), _orientation(p1, q1, q2)
    o3, o4 = _orientation(p2, q2, p1), _orientation(p2, q2, q1)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    eps = 1e-9
    return (
        (abs(o1) < eps and _on_segment(p1, p2, q1))
        or (abs(o2) < eps and _on_segment(p1, q2, q1))
        or (abs(o3) < eps and _on_segment(p2, p1, q2))
        or (abs(o4) < eps and _on_segment(p2, q1, q2))
    )


def polygon_area(points: Sequence[ROIPoint]) -> float:
    return abs(sum(
        p.x * points[(i + 1) % len(points)].y
        - points[(i + 1) % len(points)].x * p.y
        for i, p in enumerate(points)
    )) / 2.0


def validate_polygon(points: Sequence[ROIPoint], *, width: int, height: int) -> None:
    if len(points) < 3:
        raise ValueError("ROI requires at least three points.")

    seen: set[tuple[float, float]] = set()
    for point in points:
        if not 0 <= point.x <= width or not 0 <= point.y <= height:
            raise ValueError("ROI point is outside the source image.")
        key = (round(point.x, 4), round(point.y, 4))
        if key in seen:
            raise ValueError("ROI contains duplicate points.")
        seen.add(key)

    if polygon_area(points) < 25.0:
        raise ValueError("ROI polygon area is too small.")

    n = len(points)
    for i in range(n):
        a1, a2 = points[i], points[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or j == (i + 1) % n or (j + 1) % n == i:
                continue
            if _intersects(a1, a2, points[j], points[(j + 1) % n]):
                raise ValueError("ROI polygon cannot self-intersect.")

import type { ROIPoint } from "../../api/roiApi";

export function clonePoints(points: ROIPoint[]): ROIPoint[] {
  return points.map((point) => ({ ...point }));
}

export function clampPoint(
  point: ROIPoint,
  width: number,
  height: number,
): ROIPoint {
  return {
    x: Math.max(0, Math.min(width, point.x)),
    y: Math.max(0, Math.min(height, point.y)),
  };
}

export function polygonArea(points: ROIPoint[]): number {
  if (points.length < 3) return 0;

  let area = 0;

  for (let index = 0; index < points.length; index += 1) {
    const current = points[index];
    const next = points[(index + 1) % points.length];
    area += current.x * next.y - next.x * current.y;
  }

  return Math.abs(area) / 2;
}

function orientation(
  a: ROIPoint,
  b: ROIPoint,
  c: ROIPoint,
): number {
  return (b.y - a.y) * (c.x - b.x) -
    (b.x - a.x) * (c.y - b.y);
}

function onSegment(
  a: ROIPoint,
  b: ROIPoint,
  c: ROIPoint,
): boolean {
  return (
    Math.min(a.x, c.x) <= b.x &&
    b.x <= Math.max(a.x, c.x) &&
    Math.min(a.y, c.y) <= b.y &&
    b.y <= Math.max(a.y, c.y)
  );
}

function segmentsIntersect(
  p1: ROIPoint,
  q1: ROIPoint,
  p2: ROIPoint,
  q2: ROIPoint,
): boolean {
  const o1 = orientation(p1, q1, p2);
  const o2 = orientation(p1, q1, q2);
  const o3 = orientation(p2, q2, p1);
  const o4 = orientation(p2, q2, q1);

  if (o1 * o2 < 0 && o3 * o4 < 0) {
    return true;
  }

  const epsilon = 1e-9;

  return (
    (Math.abs(o1) < epsilon && onSegment(p1, p2, q1)) ||
    (Math.abs(o2) < epsilon && onSegment(p1, q2, q1)) ||
    (Math.abs(o3) < epsilon && onSegment(p2, p1, q2)) ||
    (Math.abs(o4) < epsilon && onSegment(p2, q1, q2))
  );
}

export function isSelfIntersecting(
  points: ROIPoint[],
): boolean {
  const count = points.length;

  if (count < 4) return false;

  for (let index = 0; index < count; index += 1) {
    const a1 = points[index];
    const a2 = points[(index + 1) % count];

    for (
      let candidate = index + 1;
      candidate < count;
      candidate += 1
    ) {
      if (
        candidate === index ||
        candidate === (index + 1) % count ||
        (candidate + 1) % count === index
      ) {
        continue;
      }

      const b1 = points[candidate];
      const b2 = points[(candidate + 1) % count];

      if (segmentsIntersect(a1, a2, b1, b2)) {
        return true;
      }
    }
  }

  return false;
}

export function validatePolygon(
  points: ROIPoint[],
): string | null {
  if (points.length < 3) {
    return "Add at least three points.";
  }

  if (polygonArea(points) < 25) {
    return "The polygon is too small.";
  }

  const seen = new Set<string>();

  for (const point of points) {
    const key = `${point.x.toFixed(3)}:${point.y.toFixed(3)}`;

    if (seen.has(key)) {
      return "The polygon contains duplicate points.";
    }

    seen.add(key);
  }

  if (isSelfIntersecting(points)) {
    return "The polygon cannot cross itself.";
  }

  return null;
}

export function pointToSegmentDistance(
  point: ROIPoint,
  start: ROIPoint,
  end: ROIPoint,
): number {
  const deltaX = end.x - start.x;
  const deltaY = end.y - start.y;

  if (deltaX === 0 && deltaY === 0) {
    return Math.hypot(
      point.x - start.x,
      point.y - start.y,
    );
  }

  const t = Math.max(
    0,
    Math.min(
      1,
      (
        (point.x - start.x) * deltaX +
        (point.y - start.y) * deltaY
      ) / (
        deltaX * deltaX +
        deltaY * deltaY
      ),
    ),
  );

  const projection = {
    x: start.x + t * deltaX,
    y: start.y + t * deltaY,
  };

  return Math.hypot(
    point.x - projection.x,
    point.y - projection.y,
  );
}

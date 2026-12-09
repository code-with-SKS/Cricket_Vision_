"""
Boundary / critical-frame analysis.

The boundary is modelled as a closed polygon marking the FIELD (inside = in
play). The ball's tracked trajectory is tested each frame:

* ``inside``  – ball is within the field polygon.
* ``outside`` – ball has crossed the rope.

The *critical frame* is the transition frame where the ball goes from inside
to outside. The *contact/crossing point* is the intersection of the
trajectory segment with the polygon edge between those two frames — a
geometric estimate of where the ball met the rope.

Honest caveat (keep this in the report): from a single 2-D camera view there
is no depth information, so this is a perspective-dependent estimate, not a
ground-truth measurement.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .tracking import TrackPoint


@dataclass
class BoundaryResult:
    crossed: bool
    critical_frame: Optional[int]
    contact_point: Optional[Tuple[float, float]]
    closest_frame: int
    closest_distance: float
    verdict: str            # "INSIDE", "OUTSIDE (over boundary)", "NO CROSSING"
    margin_px: float        # signed distance at the critical frame


class BoundaryRegion:
    def __init__(self, polygon: List[Tuple[float, float]]):
        if len(polygon) < 3:
            raise ValueError("Boundary polygon needs at least 3 points")
        self.polygon = np.array(polygon, dtype=np.float32)

    # ------------------------------------------------------------------ #
    def contains(self, point: Tuple[float, float]) -> bool:
        return cv2_point_polygon_test(self.polygon, point) >= 0

    def distance_to_rope(self, point: Tuple[float, float]) -> float:
        """Perpendicular distance from a point to the nearest polygon edge."""
        p = np.array(point, dtype=np.float32)
        a = self.polygon
        b = np.roll(a, -1, axis=0)
        ab = b - a
        ap = p - a
        denom = np.sum(ab * ab, axis=1) + 1e-9
        t = np.clip(np.sum(ap * ab, axis=1) / denom, 0, 1)
        proj = a + t[:, None] * ab
        return float(np.min(np.linalg.norm(p - proj, axis=1)))

    def segment_crossing(
        self, p_inside: Tuple[float, float], p_outside: Tuple[float, float]
    ) -> Optional[Tuple[float, float]]:
        """Intersection of the segment inside->outside with a polygon edge."""
        a = self.polygon
        b = np.roll(a, -1, axis=0)
        p1 = np.array(p_inside, dtype=np.float64)
        p2 = np.array(p_outside, dtype=np.float64)
        for i in range(len(a)):
            hit = _seg_seg_intersection(p1, p2, a[i].astype(np.float64), b[i].astype(np.float64))
            if hit is not None:
                return (float(hit[0]), float(hit[1]))
        return None

    # ------------------------------------------------------------------ #
    def analyse(self, history: List[TrackPoint]) -> BoundaryResult:
        if not history:
            return BoundaryResult(False, None, None, -1, float("inf"), "NO DATA", 0.0)

        inside_flags = [self.contains((p.x, p.y)) for p in history]
        distances = [self.distance_to_rope((p.x, p.y)) for p in history]

        closest_idx = int(np.argmin(distances))
        closest_dist = distances[closest_idx]

        crossed = False
        critical_frame: Optional[int] = None
        contact: Optional[Tuple[float, float]] = None
        margin = distances[closest_idx]

        for i in range(1, len(history)):
            if inside_flags[i - 1] and not inside_flags[i]:
                crossed = True
                critical_frame = history[i].frame
                contact = self.segment_crossing(
                    (history[i - 1].x, history[i - 1].y),
                    (history[i].x, history[i].y),
                )
                if contact is None:
                    contact = (history[i].x, history[i].y)
                margin = distances[i]
                break

        if crossed:
            verdict = "OUTSIDE (over boundary)"
        elif all(inside_flags):
            verdict = "INSIDE"
        else:
            verdict = "NO CROSSING"

        return BoundaryResult(
            crossed=crossed,
            critical_frame=critical_frame,
            contact_point=contact,
            closest_frame=history[closest_idx].frame,
            closest_distance=closest_dist,
            verdict=verdict,
            margin_px=margin,
        )


# ---------------------------------------------------------------------- #
def cv2_point_polygon_test(polygon: np.ndarray, point: Tuple[float, float]) -> float:
    """Point-in-polygon test; >=0 means inside/on the polygon."""
    import cv2
    return cv2.pointPolygonTest(polygon.reshape(-1, 1, 2), point, False)


def _seg_seg_intersection(p1, p2, p3, p4):
    """Return intersection point of segments p1p2 and p3p4, or None."""
    r = p2 - p1
    s = p4 - p3
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < 1e-9:
        return None
    t = ((p3[0] - p1[0]) * s[1] - (p3[1] - p1[1]) * s[0]) / denom
    u = ((p3[0] - p1[0]) * r[1] - (p3[1] - p1[1]) * r[0]) / denom
    if 0 <= t <= 1 and 0 <= u <= 1:
        return p1 + t * r
    return None

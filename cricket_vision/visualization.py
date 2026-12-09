"""Drawing overlays: boundary, ball trail, critical-frame marker, info panel."""
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .boundary import BoundaryRegion
from .tracking import TrackPoint

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (60, 200, 60)
RED = (50, 50, 235)
YELLOW = (0, 215, 255)
WHITE = (245, 245, 245)
BLACK = (20, 20, 20)


def draw_boundary(frame: np.ndarray, region: BoundaryRegion) -> None:
    pts = region.polygon.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], isClosed=True, color=WHITE, thickness=3)


def draw_trail(frame: np.ndarray, history: List[TrackPoint], trail_length: int) -> None:
    recent = history[-trail_length:]
    for a, b in zip(recent[:-1], recent[1:]):
        # coasted segments drawn dashed/dim to show prediction vs. measurement
        color = YELLOW if b.measured else (140, 140, 140)
        cv2.line(frame, (int(a.x), int(a.y)), (int(b.x), int(b.y)), color, 2)


def draw_ball(frame: np.ndarray, point: TrackPoint, radius: float = 8) -> None:
    color = GREEN if point.measured else YELLOW
    cv2.circle(frame, (int(point.x), int(point.y)), int(radius) + 4, color, 2)
    cv2.circle(frame, (int(point.x), int(point.y)), 3, RED, -1)


def draw_critical_marker(
    frame: np.ndarray,
    contact: Optional[Tuple[float, float]],
    verdict: str,
) -> None:
    if contact is None:
        return
    x, y = int(contact[0]), int(contact[1])
    cv2.drawMarker(frame, (x, y), RED, cv2.MARKER_CROSS, 34, 3)
    cv2.circle(frame, (x, y), 16, RED, 2)
    label = f"CONTACT  {verdict}"
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
    cv2.rectangle(frame, (x - 4, y - 40), (x + tw + 8, y - 40 + th + 12), BLACK, -1)
    cv2.putText(frame, label, (x + 2, y - 26), FONT, 0.6, WHITE, 2)


def draw_panel(frame: np.ndarray, lines: List[str], origin=(12, 26)) -> None:
    x0, y0 = origin
    for i, line in enumerate(lines):
        y = y0 + i * 26
        (tw, th), _ = cv2.getTextSize(line, FONT, 0.55, 2)
        cv2.rectangle(frame, (x0 - 8, y - 20), (x0 + tw + 8, y + 6), BLACK, -1)
        cv2.putText(frame, line, (x0, y), FONT, 0.55, WHITE, 2)


def draw_verdict_banner(frame: np.ndarray, shot_label: str, verdict: str, inside: bool) -> None:
    """Full-width banner across the top with the shot label and verdict."""
    h, w = frame.shape[:2]
    bar = (40, 160, 40) if inside else (40, 40, 200)   # green inside / red outside
    cv2.rectangle(frame, (0, 0), (w, 62), bar, -1)
    cv2.putText(frame, shot_label, (14, 26), FONT, 0.6, WHITE, 2)
    big = f"VERDICT: {verdict}"
    (tw, th), _ = cv2.getTextSize(big, FONT, 0.9, 2)
    cv2.putText(frame, big, (w - tw - 16, 44), FONT, 0.9, WHITE, 2)


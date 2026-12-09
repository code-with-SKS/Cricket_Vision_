"""
Colour-agnostic ball detector: handles a RED/orange ball AND a WHITE/bright ball.

Cues combined per candidate blob:
  * colour   - red/orange mask  OR  bright low-saturation (white) mask
  * shape    - convex-hull circularity + solidity
  * size     - small blob radius window
  * context  - fraction of 'field' pixels (grass OR dirt) in an annulus around it
Optional motion gate can be applied by the caller.

This is the general detector; a per-clip fine-tuned YOLO model is still the
strongest option for very small balls on broadcast footage.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class BallCandidate:
    x: float
    y: float
    radius: float
    score: float
    kind: str          # "red" | "white"


def _field_mask(hsv: np.ndarray) -> np.ndarray:
    grass = cv2.inRange(hsv, np.array([35, 50, 50]), np.array([95, 255, 255]))
    dirt = cv2.inRange(hsv, np.array([8, 40, 40]), np.array([34, 210, 210]))
    return grass | dirt


def _colour_mask(hsv: np.ndarray, kind: str) -> np.ndarray:
    if kind == "red":
        m = cv2.inRange(hsv, np.array([0, 90, 70]), np.array([30, 255, 255]))
        m |= cv2.inRange(hsv, np.array([165, 90, 70]), np.array([180, 255, 255]))
    else:
        m = cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 80, 255]))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def detect_balls(
    frame: np.ndarray,
    min_r: int = 2,
    max_r: int = 18,
    min_area: int = 6,
    max_area: int = 700,
    min_field_frac: float = 0.35,
    kinds: Tuple[str, ...] = ("red", "white"),
) -> List[BallCandidate]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    field = _field_mask(hsv)
    out: List[BallCandidate] = []
    for kind in kinds:
        mask = _colour_mask(hsv, kind)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            a = cv2.contourArea(c)
            if a < min_area or a > max_area:
                continue
            (x, y), r = cv2.minEnclosingCircle(c)
            if not (min_r <= r <= max_r):
                continue
            hull = cv2.convexHull(c)
            ha, hp = cv2.contourArea(hull), cv2.arcLength(hull, True)
            if hp <= 0 or ha <= 0:
                continue
            circ = 4 * np.pi * ha / (hp ** 2)
            solidity = a / (ha + 1e-6)
            if circ < 0.5 or solidity < 0.6:
                continue
            y0, y1 = int(max(0, y - r - 8)), int(min(frame.shape[0], y + r + 9))
            x0, x1 = int(max(0, x - r - 8)), int(min(frame.shape[1], x + r + 9))
            if y1 - y0 < 3 or x1 - x0 < 3:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d = np.hypot(xx - x, yy - y)
            ring = (d > r + 2) & (d < r + 8)
            if ring.sum() == 0:
                continue
            ff = float((field[y0:y1, x0:x1][ring] > 0).mean())
            if ff < min_field_frac:
                continue
            score = 0.5 * circ + 0.2 * solidity + 0.3 * ff
            out.append(BallCandidate(float(x), float(y), float(r), float(score), kind))
    out.sort(key=lambda b: b.score, reverse=True)
    return out



def pick_nearest(candidates: List[BallCandidate],
                 predicted: Optional[Tuple[float, float]],
                 gate: float) -> Optional[BallCandidate]:
    if not candidates:
        return None
    if predicted is None:
        return candidates[0]
    best, best_d = None, gate
    for c in candidates:
        d = float(np.hypot(c.x - predicted[0], c.y - predicted[1]))
        if d < best_d:
            best, best_d = c, d
    return best

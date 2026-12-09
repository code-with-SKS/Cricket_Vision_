"""
Green-surround ball detector for broadcast-style footage.

The classical colour detector is fooled by red advertising boards and red
clothing. A cricket ball on the field, however, is a small red/orange blob
*ringed by grass*. This detector scores each small red blob by the fraction
of green pixels in an annulus around it and keeps only those ringed by grass.

Works well for a ball on/near the ground. A ball against hoardings or in the
air needs the trained-detector path.
"""
from typing import List

import cv2
import numpy as np

from .config import DetectionConfig
from .detection import Detection


class GreenSurroundBallDetector:
    def __init__(self, cfg: DetectionConfig):
        self.cfg = cfg

    def detect(self, frame: np.ndarray) -> List[Detection]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv, np.array(self.cfg.hsv_lower), np.array(self.cfg.hsv_upper))
        red |= cv2.inRange(hsv, np.array(self.cfg.hsv_lower2), np.array(self.cfg.hsv_upper2))
        red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        green = cv2.inRange(hsv, np.array([35, 60, 60]), np.array([90, 255, 255]))

        contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out: List[Detection] = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < 8 or area > 400:
                continue
            (x, y), r = cv2.minEnclosingCircle(c)
            if not (self.cfg.min_radius <= r <= self.cfg.max_radius):
                continue
            y0, y1 = int(max(0, y - r - 8)), int(min(frame.shape[0], y + r + 9))
            x0, x1 = int(max(0, x - r - 8)), int(min(frame.shape[1], x + r + 9))
            if y1 - y0 < 3 or x1 - x0 < 3:
                continue
            patch = green[y0:y1, x0:x1]
            yy, xx = np.mgrid[y0:y1, x0:x1]
            dist = np.hypot(xx - x, yy - y)
            ring = (dist > r + 2) & (dist < r + 8)
            if ring.sum() == 0:
                continue
            gfrac = float((patch[ring] > 0).mean())
            if gfrac > 0.4:
                out.append(Detection(x, y, r, float(min(1.0, gfrac))))
        out.sort(key=lambda d: d.confidence, reverse=True)
        return out

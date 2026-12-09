"""
Ball detection.

Two interchangeable backends:

* ``classical`` – HSV colour segmentation (reddish ball) plus a Hough-circle
  fallback. No training required; works on clean, high-contrast footage. This
  is what the demo runs on.
* ``yolo``      – wraps an ultralytics YOLO model. Point ``model_path`` at a
  cricket-ball detector you have fine-tuned (a stock COCO model is weak on a
  small, fast cricket ball). This is the upgrade path for real footage.
"""
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from .config import DetectionConfig


@dataclass
class Detection:
    x: float
    y: float
    radius: float
    confidence: float


class BallDetector:
    def __init__(self, cfg: DetectionConfig):
        self.cfg = cfg
        self._model = None
        if cfg.mode == "yolo":
            self._model = self._load_yolo(cfg.model_path)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _load_yolo(model_path: Optional[str]):
        try:
            from ultralytics import YOLO  # heavy import, only if requested
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "ultralytics is not installed. Run: pip install ultralytics"
            ) from exc
        if not model_path:
            raise ValueError("mode='yolo' requires a model_path")
        return YOLO(model_path)

    # ------------------------------------------------------------------ #
    def detect(self, frame: np.ndarray) -> List[Detection]:
        if self.cfg.mode == "yolo":
            return self._detect_yolo(frame)
        return self._detect_classical(frame)

    # ------------------------------------------------------------------ #
    def _detect_classical(self, frame: np.ndarray) -> List[Detection]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(self.cfg.hsv_lower), np.array(self.cfg.hsv_upper))
        mask |= cv2.inRange(hsv, np.array(self.cfg.hsv_lower2), np.array(self.cfg.hsv_upper2))
        # CLOSE (not OPEN): fills thin holes such as a ball's seam or a 1px
        # highlight ring, so the blob stays a solid disc.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: List[Detection] = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < 4:
                continue
            (x, y), radius = cv2.minEnclosingCircle(c)
            if not (self.cfg.min_radius <= radius <= self.cfg.max_radius):
                continue
            # Circularity from the convex hull is robust to seams/notches.
            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            hull_perimeter = cv2.arcLength(hull, True)
            if hull_perimeter <= 0 or hull_area <= 0:
                continue
            circularity = 4 * np.pi * hull_area / (hull_perimeter ** 2)
            solidity = area / (hull_area + 1e-6)
            if circularity < self.cfg.min_circularity or solidity < self.cfg.min_solidity:
                continue
            conf = float(np.clip(0.5 * circularity + 0.5 * solidity, 0, 1))
            candidates.append(Detection(x, y, radius, conf))

        if candidates:
            return [max(candidates, key=lambda d: d.confidence)]

        if not self.cfg.use_hough_fallback:
            return []
        # Optional fallback: Hough circles (helps with white / low-saturation balls)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=40,
            param1=120, param2=28,
            minRadius=self.cfg.min_radius, maxRadius=self.cfg.max_radius,
        )
        if circles is not None:
            x, y, r = circles[0][0]
            return [Detection(float(x), float(y), float(r), 0.5)]
        return []

    # ------------------------------------------------------------------ #
    def _detect_yolo(self, frame: np.ndarray) -> List[Detection]:
        results = self._model.predict(frame, conf=self.cfg.conf_threshold, verbose=False)
        out: List[Detection] = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                out.append(
                    Detection(
                        x=(x1 + x2) / 2,
                        y=(y1 + y2) / 2,
                        radius=max(x2 - x1, y2 - y1) / 2,
                        confidence=float(box.conf[0]),
                    )
                )
        return out

"""
Single-ball tracking with a constant-velocity Kalman filter.

The filter predicts the ball's next position every frame and is corrected by
the nearest detection inside a gating radius. When no detection is available
(ball hidden behind a player, motion blur, colour drop-out) the tracker
*coasts* on its prediction for up to ``max_missed`` frames instead of losing
the ball. This is the property that makes boundary review usable on real
clips.
"""
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from .config import TrackingConfig
from .detection import Detection


@dataclass
class TrackPoint:
    frame: int
    x: float
    y: float
    measured: bool          # True if a real detection corrected the filter


class BallTracker:
    def __init__(self, cfg: TrackingConfig):
        self.cfg = cfg
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                              [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                             [0, 1, 0, 1],
                                             [0, 0, 1, 0],
                                             [0, 0, 0, 1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)

        self.initialized = False
        self.missed = 0
        self.history: List[TrackPoint] = []

    # ------------------------------------------------------------------ #
    def step(self, detections: List[Detection], frame_idx: int) -> Optional[TrackPoint]:
        if not self.initialized:
            if not detections:
                return None
            best = max(detections, key=lambda d: d.confidence)
            self.kf.statePost = np.array(
                [[best.x], [best.y], [0.0], [0.0]], np.float32
            )
            self.initialized = True
            point = TrackPoint(frame_idx, best.x, best.y, True)
            self.history.append(point)
            return point

        pred = self.kf.predict()
        px, py = float(pred[0, 0]), float(pred[1, 0])

        match = self._associate(detections, px, py)
        if match is not None:
            self.kf.correct(np.array([[match.x], [match.y]], np.float32))
            self.missed = 0
            state = self.kf.statePost
            point = TrackPoint(frame_idx, float(state[0, 0]), float(state[1, 0]), True)
        else:
            self.missed += 1
            if self.missed > self.cfg.max_missed:
                self.initialized = False
                return None
            point = TrackPoint(frame_idx, px, py, False)  # coasted

        self.history.append(point)
        return point

    # ------------------------------------------------------------------ #
    def _associate(self, detections: List[Detection], px: float, py: float) -> Optional[Detection]:
        best, best_d = None, self.cfg.gate_distance
        for d in detections:
            dist = float(np.hypot(d.x - px, d.y - py))
            if dist < best_d:
                best, best_d = d, dist
        return best

    
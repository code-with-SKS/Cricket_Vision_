"""
Player movement / weight-transfer analysis (Feature 2).

Pose estimation uses MediaPipe when it is installed; the module degrades
gracefully (returns no keypoints) when it is not, so the ball/boundary
pipeline keeps working on any machine.

Weight transfer here is a HEURISTIC built on keypoints, not a force or a
medical measurement. We track a horizontal centre-of-mass proxy (mean of the
hip keypoints) across the movement, split the sequence into the three phases
from the proposal (preparation -> movement -> execution), and report the
direction and timing of the shift.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

try:  # optional dependency
    import mediapipe as mp  # type: ignore
    _HAS_MEDIAPIPE = True
except Exception:  # pragma: no cover
    mp = None
    _HAS_MEDIAPIPE = False

from .config import PoseConfig


Keypoints = Dict[str, Tuple[float, float]]  # name -> (x, y) in pixels


@dataclass
class MovementAnalysis:
    available: bool
    phases: List[str] = field(default_factory=list)
    transfer_direction: str = "unknown"      # "front foot" / "back foot" / "neutral"
    transfer_frame: Optional[int] = None
    com_series: List[Tuple[int, float]] = field(default_factory=list)
    note: str = ""


class PoseEstimator:
    def __init__(self, cfg: PoseConfig):
        self.cfg = cfg
        self.available = _HAS_MEDIAPIPE and cfg.enabled
        self._pose = None
        if self.available:
            self._pose = mp.solutions.pose.Pose(
                model_complexity=cfg.model_complexity,
                min_detection_confidence=cfg.min_detection_confidence,
            )

    def estimate(self, frame_bgr: np.ndarray) -> Optional[Keypoints]:
        if not self.available:
            return None
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._pose.process(rgb)
        if not res.pose_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        names = {
            "left_shoulder": 11, "right_shoulder": 12,
            "left_hip": 23, "right_hip": 24,
            "left_knee": 25, "right_knee": 26,
            "left_ankle": 27, "right_ankle": 28,
        }
        out: Keypoints = {}
        for name, idx in names.items():
            lm = res.pose_landmarks.landmark[idx]
            out[name] = (lm.x * w, lm.y * h)
        return out

    def close(self):
        if self._pose is not None:
            self._pose.close()


class WeightTransferAnalyzer:
    """Turns a sequence of per-frame keypoints into a phase/direction report."""

    def __init__(self, min_frames: int = 8):
        self.min_frames = min_frames

    def analyse(self, frames: List[Tuple[int, Optional[Keypoints]]]) -> MovementAnalysis:
        com_series: List[Tuple[int, float]] = []
        for frame_idx, kp in frames:
            if not kp:
                continue
            hips = [kp.get("left_hip"), kp.get("right_hip")]
            hips = [h for h in hips if h is not None]
            if not hips:
                continue
            com_x = float(np.mean([h[0] for h in hips]))
            com_series.append((frame_idx, com_x))

        if len(com_series) < self.min_frames:
            return MovementAnalysis(
                available=False,
                note="Not enough pose keypoints (needs clear, full-body footage).",
            )

        xs = np.array([c for _, c in com_series], dtype=float)
        net_shift = float(xs[-1] - xs[0])
        direction = "neutral"
        if net_shift > 8:
            direction = "front foot"
        elif net_shift < -8:
            direction = "back foot"

        # Phase split by thirds of the tracked window (prep / movement / execution)
        n = len(com_series)
        third = max(1, n // 3)
        phases = ["preparation"] * third + ["movement"] * third + ["execution"] * (n - 2 * third)

        # Frame of peak horizontal velocity = moment of transfer
        vel = np.abs(np.diff(xs)) if n > 1 else np.array([0.0])
        peak = int(np.argmax(vel)) if len(vel) else 0
        transfer_frame = com_series[min(peak, n - 1)][0]

        return MovementAnalysis(
            available=True,
            phases=phases,
            transfer_direction=direction,
            transfer_frame=transfer_frame,
            com_series=com_series,
            note="Heuristic estimate from keypoints; supports coaching, not a measurement.",
        )

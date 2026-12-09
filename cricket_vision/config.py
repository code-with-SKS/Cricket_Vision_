"""
Central configuration for the Cricket Vision pipeline.

Everything tunable lives here so the modules stay small and the pipeline
stays reproducible. Values are deliberately conservative defaults that work
on clean, recorded footage with a stable camera.
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class DetectionConfig:
    # "classical" -> HSV colour blob + Hough-circle fallback (no training needed)
    # "yolo"      -> plug in a fine-tuned ultralytics YOLO model path
    mode: str = "classical"
    model_path: Optional[str] = None      # e.g. "models/cricket_ball_yolov8n.pt"
    conf_threshold: float = 0.25
    # classical params
    min_radius: int = 3
    max_radius: int = 40
    hsv_lower: Tuple[int, int, int] = (0, 120, 90)      # reddish
    hsv_upper: Tuple[int, int, int] = (12, 255, 255)
    hsv_lower2: Tuple[int, int, int] = (168, 120, 90)   # wrap-around red
    hsv_upper2: Tuple[int, int, int] = (180, 255, 255)
    min_circularity: float = 0.55
    min_solidity: float = 0.75
    # Hough-circle fallback is off by default: on real clips it tends to grab
    # large round objects (helmets, fielders) and hijack the track.
    use_hough_fallback: bool = False


@dataclass
class TrackingConfig:
    max_missed: int = 18          # frames the tracker may coast without a detection
    gate_distance: float = 90.0   # max px between prediction and a detection to associate


@dataclass
class BoundaryConfig:
    # Polygon (list of (x, y)) describing the FIELD region (inside = in play).
    # Anything outside the polygon has crossed the rope.
    polygon: Optional[list] = None
    # A frame is flagged as "critical" when the ball is within this many px of the rope.
    near_threshold_px: float = 25.0


@dataclass
class PoseConfig:
    enabled: bool = True
    model_complexity: int = 1     # MediaPipe: 0 fast, 1 balanced, 2 accurate
    min_detection_confidence: float = 0.5


@dataclass
class PipelineConfig:
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    boundary: BoundaryConfig = field(default_factory=BoundaryConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    trail_length: int = 40        # how many past ball positions to draw
    output_fps: Optional[float] = None   # None -> keep source fps

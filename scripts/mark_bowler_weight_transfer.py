"""Track a bowler and render weight-transfer plus run-up-speed graphics.

The front/rear bar is an image-plane pelvis-position proxy, not measured force
or actual weight distribution.

Robustness: people cut off by the frame edge or with too few visible joints are
never treated as the bowler, a camera cut/graphics wipe resets tracking, the
bowler must be seen for a few frames before being drawn, and the meter blanks
("--") instead of showing a stale value once readings stop.

Example (run from the project root):
    python scripts/mark_bowler_weight_transfer.py videos/starcsideon.mp4 --front-foot right
"""
from __future__ import annotations

import argparse
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "yolov8n-pose.pt"

# Ultralytics COCO-17: nose=0 (head proxy), shoulders=5/6, elbows=7/8,
# hips=11/12, knees=13/14, ankles=15/16.
LANDMARKS = {
    "shoulders": (5, 6),
    "elbows": (7, 8),
    "wrists": (9, 10),
    "hips": (11, 12),
    "knees": (13, 14),
    "ankles": (15, 16),
}
POSE_LINES = (
    (5, 6),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (12, 14), (13, 15), (14, 16),
)
COLORS = {
    "shoulders": (255, 170, 55),
    "elbows": (70, 220, 245),
    "wrists": (80, 170, 255),
    "hips": (225, 95, 220),
    "knees": (80, 225, 130),
    "ankles": (255, 210, 75),
}
KEYPOINT_COLOR = {point: color for name, points in LANDMARKS.items()
                  for point in points for color in (COLORS[name],)}


# Joints that must be visible for a detection to count as a full-body bowler.
CORE_JOINTS = (5, 6, 11, 12, 13, 14, 15, 16)
MIN_CORE_VISIBLE = 6      # of the 8 core joints
EDGE_MARGIN = 0.012       # fraction of frame; people cut off by the edge are rejected
LOCK_FRAMES = 4           # consecutive valid frames before a bowler is drawn
BIAS_HOLD_FRAMES = 10     # keep the last bar value briefly after the bowler is lost
LOST_RESET_FRAMES = 4     # drop smoothed pose after this many frames without a bowler
CUT_THRESHOLD = 0.5       # histogram distance that counts as a camera cut


def estimate_camera_transform(previous_gray: np.ndarray, current_gray: np.ndarray,
                              previous_box: np.ndarray | None) -> np.ndarray:
    """Estimate background camera motion so it is removed from bowler motion."""
    mask = np.full(previous_gray.shape, 255, dtype=np.uint8)
    if previous_box is not None:
        x1, y1, x2, y2 = previous_box.astype(int)
        padx, pady = max(20, (x2 - x1) // 2), max(20, (y2 - y1) // 3)
        cv2.rectangle(mask, (max(0, x1 - padx), max(0, y1 - pady)),
                      (min(mask.shape[1] - 1, x2 + padx),
                       min(mask.shape[0] - 1, y2 + pady)), 0, -1)
    old_points = cv2.goodFeaturesToTrack(previous_gray, maxCorners=180,
                                         qualityLevel=0.01, minDistance=8,
                                         mask=mask, blockSize=5)
    if old_points is None or len(old_points) < 8:
        return np.eye(2, 3, dtype=np.float32)
    new_points, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray, current_gray, old_points, None, winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if new_points is None or status is None:
        return np.eye(2, 3, dtype=np.float32)
    good_old = old_points[status.ravel() == 1]
    good_new = new_points[status.ravel() == 1]
    if len(good_old) < 8:
        return np.eye(2, 3, dtype=np.float32)
    affine, _ = cv2.estimateAffinePartial2D(
        good_old, good_new, method=cv2.RANSAC, ransacReprojThreshold=3.0,
        maxIters=1000,
    )
    return affine.astype(np.float32) if affine is not None else np.eye(2, 3, dtype=np.float32)


class RunupSpeedEstimator:
    """Estimate frame-by-frame speed using source timestamps and apparent scale."""

    def __init__(self, fps: float, frame_height: int,
                 athlete_height_m: float = 1.80, vertical_fov: float = 65.0):
        self.fps = fps
        self.focal = frame_height / (2.0 * math.tan(math.radians(vertical_fov) / 2.0))
        self.athlete_height_m = athlete_height_m
        self.previous_gray = None
        self.previous_box = None
        self.previous_foot = None
        self.previous_track_id = None
        self.depth_history: deque[tuple[float, float]] = deque(
            maxlen=max(30, round(fps * 1.25)))
        self.lateral_history: deque[float] = deque(maxlen=9)
        self.cumulative_zoom = 1.0
        self.displayed_speed = None
        self.frame_index = 0
        self.missing = 0
        self.last_timestamp: float | None = None
        self.previous_timestamp: float | None = None

    def reset(self) -> None:
        self.previous_gray = self.previous_box = self.previous_foot = None
        self.previous_track_id = None
        self.depth_history.clear()
        self.lateral_history.clear()
        self.cumulative_zoom = 1.0
        self.displayed_speed = None
        self.missing = 0
        self.last_timestamp = None
        self.previous_timestamp = None

    def update(self, frame: np.ndarray, box: np.ndarray | None,
               points: np.ndarray | None, confidence: np.ndarray | None,
               track_id: int | None, threshold: float,
               timestamp_sec: float | None = None) -> float | None:
        if (timestamp_sec is not None and math.isfinite(timestamp_sec)
                and timestamp_sec >= 0
                and (self.last_timestamp is None or timestamp_sec > self.last_timestamp)):
            now = float(timestamp_sec)
        else:
            now = self.frame_index / self.fps
            if self.last_timestamp is not None:
                now = max(now, self.last_timestamp + 1.0 / self.fps)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        affine = (estimate_camera_transform(self.previous_gray, gray, self.previous_box)
                  if self.previous_gray is not None else np.eye(2, 3, dtype=np.float32))
        affine_scale = math.sqrt(float(affine[0, 0] ** 2 + affine[1, 0] ** 2))
        if 0.85 < affine_scale < 1.18:
            self.cumulative_zoom = float(np.clip(self.cumulative_zoom * affine_scale,
                                                 0.55, 1.8))
        if box is None or points is None:
            self.missing += 1
            self.previous_foot = self.previous_box = self.previous_track_id = None
            self.depth_history.clear()
            self.lateral_history.clear()
            if self.missing > round(0.5 * self.fps):
                self.displayed_speed = None
            self.previous_gray = gray
            self.last_timestamp = now
            self.frame_index += 1
            return self.displayed_speed

        if (track_id is not None and self.previous_track_id is not None
                and track_id != self.previous_track_id):
            self.previous_foot = None
            self.depth_history.clear()
            self.lateral_history.clear()
            self.displayed_speed = None
        self.missing = 0
        x1, y1, x2, y2 = (float(v) for v in box)
        foot = np.array([(x1 + x2) * 0.5, y2], dtype=np.float32)
        if confidence is not None:
            ankles = points[[15, 16]]
            visible = ((confidence[[15, 16]] >= threshold)
                       & (ankles[:, 0] > 0) & (ankles[:, 1] > 0))
            if visible.any():
                foot = ankles[visible].mean(axis=0).astype(np.float32)
        normalized_height = max(20.0, (y2 - y1) / self.cumulative_zoom)
        depth = self.focal * self.athlete_height_m / normalized_height
        if (self.previous_foot is not None and self.previous_box is not None
                and self.previous_timestamp is not None):
            transformed = affine[:, :2] @ self.previous_foot + affine[:, 2]
            lateral_px = float(foot[0] - transformed[0])
            delta_t = now - self.previous_timestamp
            if 0.008 <= delta_t <= 0.5:
                lateral_mps = lateral_px * depth / self.focal / delta_t
                self.lateral_history.append(lateral_mps)

        self.depth_history.append((now, depth))
        target_time = now - 0.35
        older = [item for item in self.depth_history if item[0] <= target_time]
        if older:
            old_time, old_depth = older[-1]
            elapsed = now - old_time
            recent = [value for sample_time, value in self.depth_history
                      if now - 0.12 <= sample_time <= now]
            stable_depth = float(np.median(recent)) if recent else depth
            if elapsed > 0:
                depth_speed = abs(stable_depth - old_depth) / elapsed
                lateral_speed = abs(float(np.median(self.lateral_history))) if self.lateral_history else 0.0
                raw_speed = math.hypot(depth_speed, lateral_speed) * 3.6
                self.displayed_speed = (raw_speed if self.displayed_speed is None
                                        else 0.20 * raw_speed + 0.80 * self.displayed_speed)
        self.previous_gray = gray
        self.previous_box = np.asarray(box, dtype=np.float32).copy()
        self.previous_foot = foot
        self.previous_track_id = track_id
        self.previous_timestamp = now
        self.last_timestamp = now
        self.frame_index += 1
        return self.displayed_speed


def draw_runup_speed(frame: np.ndarray, speed: float | None) -> None:
    """Draw speed using the same panel colors and typography as transfer."""
    h, w = frame.shape[:2]
    scale = max(0.62, min(1.15, w / 1050.0))
    margin = max(12, round(28 * scale))
    panel_w = min(w - 2 * margin, round(330 * scale))
    panel_h = round(88 * scale)
    x = w - margin - panel_w
    y = margin
    x2, y2 = x + panel_w, y + panel_h
    header_h = round(36 * scale)
    layer = frame.copy()
    cv2.rectangle(layer, (x, y), (x2, y2), (242, 245, 249), -1, cv2.LINE_AA)
    cv2.rectangle(layer, (x, y), (x2, y + header_h), (207, 218, 230), -1,
                  cv2.LINE_AA)
    cv2.rectangle(layer, (x, y), (x2, y2), (255, 255, 255),
                  max(1, round(2 * scale)), cv2.LINE_AA)
    cv2.addWeighted(layer, 0.94, frame, 0.06, 0, dst=frame)

    left = x + round(18 * scale)
    cv2.putText(frame, "RUN-UP SPEED", (left, y + round(25 * scale)),
                cv2.FONT_HERSHEY_DUPLEX, 0.68 * scale, (24, 35, 49),
                max(1, round(2 * scale)), cv2.LINE_AA)
    value = "-- km/h" if speed is None else f"{speed:.1f} km/h"
    cv2.putText(frame, value, (left, y + round(67 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43 * scale, (38, 48, 64),
                max(1, round(scale)), cv2.LINE_AA)


def is_valid_bowler(box, keypoint_conf, width: int, height: int,
                    threshold: float) -> bool:
    """Reject spectators, cut-off people and graphics-wipe false detections."""
    x1, y1, x2, y2 = (float(v) for v in box)
    box_w, box_h = x2 - x1, y2 - y1
    if box_h < height * 0.10 or box_w < width * 0.02:
        return False
    mx, my = width * EDGE_MARGIN, height * EDGE_MARGIN
    if x1 < mx or y1 < my or x2 > width - mx or y2 > height - my:
        return False
    if keypoint_conf is None:
        return True
    visible = int(np.sum(np.asarray(keypoint_conf)[list(CORE_JOINTS)] >= threshold))
    return visible >= MIN_CORE_VISIBLE


def frame_signature(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
    return cv2.normalize(hist, hist).flatten()


def choose_bowler(result, width: int, height: int, threshold: float = 0.25) -> int | None:
    """Choose the largest, mostly visible person, favoring a central bowler."""
    if result.boxes is None or len(result.boxes) == 0:
        return None
    boxes = result.boxes.xyxy.cpu().numpy()
    keypoints = result.keypoints.xy.cpu().numpy() if result.keypoints is not None else None
    keypoint_conf = (result.keypoints.conf.cpu().numpy()
                     if result.keypoints is not None and result.keypoints.conf is not None
                     else None)
    candidates: list[tuple[float, int]] = []
    for idx, (x1, y1, x2, y2) in enumerate(boxes):
        box_w, box_h = max(0.0, x2 - x1), max(0.0, y2 - y1)
        if not is_valid_bowler((x1, y1, x2, y2),
                               keypoint_conf[idx] if keypoint_conf is not None else None,
                               width, height, threshold):
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        center_penalty = abs(cx - width * 0.5) / max(1.0, width)
        lower_body_bonus = cy / max(1.0, height)
        visible = 1.0
        if keypoint_conf is not None:
            # Reward full, pose-visible players over partially cropped people.
            visible = float(np.mean(keypoint_conf[idx, [5, 6, 11, 12, 13, 14, 15, 16]] > 0.20))
        score = (box_h / height) + 0.45 * (box_w * box_h / (width * height))
        score += 0.16 * lower_body_bonus + 0.18 * visible - 0.20 * center_penalty
        candidates.append((score, idx))
    return max(candidates)[1] if candidates else None


def draw_pose(frame: np.ndarray, points: np.ndarray, confidence: np.ndarray,
              threshold: float) -> None:
    min_dim = min(frame.shape[:2])
    radius = max(3, min(9, round(min_dim * 0.006)))
    line_width = max(1, min(3, round(min_dim * 0.002)))
    layer = frame.copy()
    for start, end in POSE_LINES:
        if (confidence[start] < threshold or confidence[end] < threshold):
            continue
        p1 = tuple(np.round(points[start]).astype(int))
        p2 = tuple(np.round(points[end]).astype(int))
        cv2.line(layer, p1, p2, (12, 18, 26), line_width + 2, cv2.LINE_AA)
        cv2.line(layer, p1, p2, (255, 255, 255), line_width, cv2.LINE_AA)
    cv2.addWeighted(layer, 0.78, frame, 0.22, 0, dst=frame)

    # White joint dots with a dark outline remain visible against bright kits.
    for idx in KEYPOINT_COLOR:
        if confidence[idx] < threshold:
            continue
        x, y = np.round(points[idx]).astype(int)
        if not (0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]):
            continue
        cv2.circle(frame, (x, y), radius + 2, (15, 20, 28), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), radius, (255, 255, 255), -1, cv2.LINE_AA)


def smooth_pose_points(current: np.ndarray, confidence: np.ndarray,
                       previous: np.ndarray | None, gaps: np.ndarray,
                       threshold: float, frame_height: int) -> np.ndarray:
    """Dampen pose jitter while allowing fast-moving joints to catch up."""
    if previous is None or previous.shape != current.shape:
        gaps[:] = 0
        return current.astype(float, copy=True)

    smoothed = previous.copy()
    reset_after = 4
    motion_scale = max(12.0, frame_height * 0.035)
    for idx, point in enumerate(current):
        if confidence[idx] < threshold:
            gaps[idx] += 1
            continue
        if gaps[idx] > reset_after:
            smoothed[idx] = point
        else:
            movement = float(np.linalg.norm(point - previous[idx]))
            # Strong smoothing for small detector jitter; reduce it as the joint
            # moves quickly so the overlay does not visibly lag behind.
            alpha = 0.28 + 0.52 * min(1.0, movement / motion_scale)
            smoothed[idx] = previous[idx] + alpha * (point - previous[idx])
        gaps[idx] = 0
    return smoothed


def front_foot_position_bias(points: np.ndarray, confidence: np.ndarray,
                             threshold: float, front_foot: str) -> float:
    """Project pelvis position between rear/front ankles (0 rear, 1 front)."""
    # COCO keypoints: left ankle=15, right ankle=16.
    front_ankle, rear_ankle = ((15, 16) if front_foot == "left" else (16, 15))
    needed = (front_ankle, rear_ankle, 11, 12)
    if any(i >= len(points) or confidence[i] < threshold for i in needed):
        return float("nan")
    rear = points[rear_ankle].astype(float)
    axis = points[front_ankle].astype(float) - rear
    length_sq = float(np.dot(axis, axis))
    if length_sq < 36.0:
        return float("nan")
    pelvis = (points[11].astype(float) + points[12].astype(float)) * 0.5
    return float(np.clip(np.dot(pelvis - rear, axis) / length_sq, 0.0, 1.0))


def draw_transfer_graphic(frame: np.ndarray, front_bias: float,
                          athlete_name: str, estimate_profile: str) -> None:
    """Draw a broadcast-style back/forward pose-position graphic."""
    h, w = frame.shape[:2]
    scale = max(0.62, min(1.15, w / 1050.0))
    margin = max(12, round(28 * scale))
    panel_w = min(w - 2 * margin, round(720 * scale))
    panel_h = round(174 * scale)
    x, y = margin, max(margin, h - panel_h - margin)
    x2, y2 = x + panel_w, y + panel_h
    layer = frame.copy()
    cv2.rectangle(layer, (x, y), (x2, y2), (242, 245, 249), -1, cv2.LINE_AA)
    cv2.rectangle(layer, (x, y), (x2, y + round(55 * scale)), (207, 218, 230),
                  -1, cv2.LINE_AA)
    cv2.rectangle(layer, (x, y), (x2, y2), (255, 255, 255),
                  max(1, round(2 * scale)), cv2.LINE_AA)
    cv2.addWeighted(layer, 0.94, frame, 0.06, 0, dst=frame)

    left = x + round(18 * scale)
    title_scale = 0.68 * scale
    title_thickness = max(1, round(2 * scale))
    cv2.putText(frame, "WEIGHT TRANSFER", (left, y + round(28 * scale)),
                cv2.FONT_HERSHEY_DUPLEX, title_scale, (24, 35, 49),
                title_thickness, cv2.LINE_AA)
    name_scale = 0.43 * scale
    name = athlete_name.strip().upper()[:28]
    cv2.putText(frame, name, (left, y + round(47 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, name_scale, (48, 63, 82),
                max(1, round(scale)), cv2.LINE_AA)

    bx1, bx2 = left, x2 - round(18 * scale)
    by1, by2 = y + round(82 * scale), y + round(110 * scale)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (202, 211, 222), -1, cv2.LINE_AA)
    if np.isfinite(front_bias):
        # Use the full ankle-to-ankle pelvis projection as the position estimate,
        # matching the earlier transfer calculation; this is not foot force.
        if estimate_profile == "bowling":
            # Reference calibration: keep the estimate dynamic around the
            # observed transfer range without forcing it to stop at 80%.
            front_pct = int(round(50 + (front_bias - 0.5) * 65))
        else:
            front_pct = int(np.clip(round(front_bias * 100.0), 0, 100))
        rear_pct = 100 - front_pct
        split = int(bx1 + (bx2 - bx1) * rear_pct / 100.0)
        cv2.rectangle(frame, (bx1, by1), (split, by2), (59, 63, 190), -1, cv2.LINE_AA)
        cv2.rectangle(frame, (split, by1), (bx2, by2), (230, 143, 43), -1, cv2.LINE_AA)
        cv2.line(frame, (split, by1 - round(3 * scale)),
                 (split, by2 + round(3 * scale)), (250, 250, 250),
                 max(2, round(2 * scale)), cv2.LINE_AA)
        rear_text, front_text = f"{rear_pct}%  BACK", f"FORWARD  {front_pct}%"
    else:
        rear_text, front_text = "--  BACK", "FORWARD  --"
    text_scale, thick = 0.43 * scale, max(1, round(scale))
    cv2.putText(frame, rear_text, (left, y + round(131 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, text_scale, (38, 48, 64), thick, cv2.LINE_AA)
    front_width = cv2.getTextSize(front_text, cv2.FONT_HERSHEY_SIMPLEX,
                                  text_scale, thick)[0][0]
    cv2.putText(frame, front_text, (x2 - round(18 * scale) - front_width,
                                   y + round(131 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, text_scale, (38, 48, 64), thick, cv2.LINE_AA)
    cv2.putText(frame, "2-D POSITION ESTIMATE · NOT FOOT PRESSURE",
                (left, y2 - round(8 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                0.28 * scale, (86, 101, 120), 1, cv2.LINE_AA)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", default=str(ROOT / "videos" / "starcsideon.mp4"))
    parser.add_argument("--role", choices=("bowler",), default="bowler")
    parser.add_argument("--athlete-name", default="",
                        help="Name shown in the weight-transfer graphic.")
    parser.add_argument("--estimate-profile", choices=("bowling", "standard"),
                        default="bowling", help="Bowling transfer calibration.")
    parser.add_argument("--output", default=str(ROOT / "output" / "bowling_weight_transfer_speed.mp4"))
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Ultralytics pose weights")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--det-confidence", type=float, default=0.20)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--slow-factor", type=float, default=3.0,
                        help="Playback slowdown; 3 means one-third speed")
    parser.add_argument("--front-foot", choices=("left", "right"),
                        default="right", help="Bowler's front-foot keypoint side.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0 <= args.confidence <= 1 or not 0 <= args.det_confidence <= 1:
        raise SystemExit("Confidence thresholds must be between 0 and 1.")
    if args.slow_factor < 1:
        raise SystemExit("--slow-factor must be 1 or greater.")
    source = Path(args.video).expanduser().resolve()
    if args.athlete_name.strip():
        athlete_name = args.athlete_name.strip()
    elif "starc" in source.stem.lower():
        athlete_name = "MITCHELL STARC"
    else:
        athlete_name = source.stem.replace("_", " ").replace("-", " ").upper()
    estimate_profile = args.estimate_profile
    model_path = Path(args.model).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if not source.is_file():
        raise SystemExit(f"Input video not found: {source}")
    if not model_path.is_file():
        raise SystemExit(f"Pose model not found: {model_path}")

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SystemExit(f"Could not open input video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if np.isfinite(fps) and fps > 0 else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    output.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(str(source))
    # Run-up speed uses source-frame timing (fps); only playback is slowed.
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps / args.slow_factor, (width, height))
    if not cap.isOpened() or not writer.isOpened():
        cap.release()
        writer.release()
        raise SystemExit(f"Could not reopen input or create output video: {output}")

    target_id: int | None = None
    found_target = False
    rendered = 0
    smoothed_bias = float("nan")
    smoothed_points: np.ndarray | None = None
    smoothed_track_id: int | None = None
    joint_gaps = np.zeros(17, dtype=np.int32)
    stable_count = 0          # consecutive frames the same valid bowler was seen
    last_track_id: int | None = None
    missed_frames = 0         # frames in a row with no drawable bowler
    bias_gap = 0              # frames in a row without a fresh bias reading
    prev_signature: np.ndarray | None = None
    front_foot = args.front_foot
    speed_estimator = RunupSpeedEstimator(fps, height)
    peak_speeds: list[float] = []

    def reset_state() -> None:
        """Forget the bowler completely (camera cut / graphics wipe)."""
        nonlocal target_id, smoothed_bias, smoothed_points, smoothed_track_id
        nonlocal stable_count, last_track_id, missed_frames, bias_gap
        target_id = None
        smoothed_bias = float("nan")
        smoothed_points = None
        smoothed_track_id = None
        joint_gaps[:] = 0
        stable_count = 0
        last_track_id = None
        missed_frames = 0
        bias_gap = 0
        speed_estimator.reset()
        predictor = getattr(model, "predictor", None)
        for tracker in getattr(predictor, "trackers", None) or []:
            try:
                tracker.reset()
            except Exception:
                pass

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            signature = frame_signature(frame)
            if (prev_signature is not None and cv2.compareHist(
                    prev_signature, signature, cv2.HISTCMP_BHATTACHARYYA) > CUT_THRESHOLD):
                reset_state()
            prev_signature = signature
            result = model.track(
                frame, persist=True, tracker="bytetrack.yaml",
                imgsz=args.imgsz, conf=args.det_confidence, verbose=False,
            )[0]
            keypoint_conf_all = (result.keypoints.conf.cpu().numpy()
                                 if result.keypoints is not None
                                 and result.keypoints.conf is not None else None)
            boxes_all = (result.boxes.xyxy.cpu().numpy()
                         if result.boxes is not None and len(result.boxes) else None)
            track_ids = (result.boxes.id.int().cpu().numpy()
                         if result.boxes is not None and result.boxes.id is not None
                         else None)
            selected: int | None = None
            if boxes_all is not None:
                if target_id is not None and track_ids is not None:
                    match = np.flatnonzero(track_ids == target_id)
                    if len(match):
                        selected = int(match[0])
                if selected is None:
                    selected = choose_bowler(result, width, height, args.confidence)
                    if selected is not None and track_ids is not None:
                        target_id = int(track_ids[selected])
            # A tracked person only counts when the pose is a full-body bowler.
            if selected is not None and not is_valid_bowler(
                    boxes_all[selected],
                    keypoint_conf_all[selected] if keypoint_conf_all is not None else None,
                    width, height, args.confidence):
                selected = None
            speed_box = None
            speed_points = None
            speed_confidence = None
            speed_track_id = None
            if selected is not None and result.keypoints is not None:
                selected_track_id = (int(track_ids[selected])
                                     if track_ids is not None else None)
                if selected_track_id is not None and selected_track_id == last_track_id:
                    stable_count += 1
                elif selected_track_id is None:
                    stable_count += 1
                else:
                    stable_count = 1
                last_track_id = selected_track_id
                if (smoothed_points is not None and selected_track_id is not None
                        and smoothed_track_id is not None
                        and selected_track_id != smoothed_track_id):
                    smoothed_points = None
                    joint_gaps[:] = 0
                if selected_track_id is not None:
                    smoothed_track_id = selected_track_id
                points = result.keypoints.xy[selected].cpu().numpy()
                confidence = (keypoint_conf_all[selected] if keypoint_conf_all is not None
                              else np.ones(len(points), dtype=float))
                speed_box = boxes_all[selected]
                speed_points = points
                speed_confidence = confidence
                speed_track_id = selected_track_id
                smoothed_points = smooth_pose_points(
                    points, confidence, smoothed_points, joint_gaps,
                    args.confidence, height,
                )
                missed_frames = 0
                if stable_count >= LOCK_FRAMES:
                    draw_pose(frame, smoothed_points, confidence, args.confidence)
                    found_target = True
                    observed_bias = front_foot_position_bias(
                        points, confidence, args.confidence, front_foot,
                    )
                    if np.isfinite(observed_bias):
                        smoothed_bias = (observed_bias if not np.isfinite(smoothed_bias)
                                         else 0.25 * observed_bias + 0.75 * smoothed_bias)
                        bias_gap = 0
                    else:
                        bias_gap += 1
                else:
                    bias_gap += 1
            else:
                stable_count = 0
                last_track_id = None
                missed_frames += 1
                bias_gap += 1
                if missed_frames > LOST_RESET_FRAMES:
                    smoothed_points = None
                    joint_gaps[:] = 0
            # Never show a stale value: blank the meter once readings stop.
            if bias_gap > BIAS_HOLD_FRAMES:
                smoothed_bias = float("nan")
            speed = speed_estimator.update(
                frame, speed_box, speed_points, speed_confidence,
                speed_track_id, args.confidence,
                cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0,
            )
            if speed is not None:
                peak_speeds.append(speed)
            draw_transfer_graphic(frame, smoothed_bias, athlete_name, estimate_profile)
            draw_runup_speed(frame, speed)
            writer.write(frame)
            rendered += 1
            if rendered % 60 == 0 or (total and rendered == total):
                print(f"Processed {rendered}/{total or '?'} frames", flush=True)
    finally:
        cap.release()
        writer.release()

    print(f"Saved pose-marked video: {output}")
    if not found_target:
        print(f"No {args.role} pose was detected. Try a clearer, less distant clip or higher --imgsz.")
    print(f"Playback slowed by {args.slow_factor:g}x; the head marker is omitted.")
    print("The front/rear meter is a pelvis-position proxy, not a force measurement.")
    if peak_speeds:
        print(f"Approximate tracked run-up peak: {max(peak_speeds):.1f} km/h")
    print("Run-up speed uses source-frame timestamps; metric scale assumes a 1.8 m athlete and 65-degree vertical camera field of view.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

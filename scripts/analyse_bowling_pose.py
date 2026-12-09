"""Track and draw a bowler's visible body keypoints through every video frame."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


# COCO-17: nose 0; shoulders 5/6; elbows 7/8; wrists 9/10;
# hips 11/12; knees 13/14; ankles 15/16.
POINTS = (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
HEAD = 0
LEFT_POINTS = frozenset((5, 7, 9, 11, 13, 15))
# COCO-17 limb and torso connections, using the same indices as POINTS.
SKELETON = (
    (0, 5), (0, 6), (5, 6),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)
SEQUENCE_CAPTIONS = (
    ("RUN-UP", "Smooth, controlled and well-balanced.", "body"),
    ("BOWLING HAND", "The bowling arm works freely through the action.", "bowling"),
    ("NON-BOWLING HAND", "The non-bowling arm provides direction and balance.", "non_bowling"),
)


def args_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a point-only pose-marker video for a bowling clip."
    )
    parser.add_argument("video", help="Input bowling video path")
    parser.add_argument(
        "--view", choices=("front", "side", "auto"), default="auto",
        help="Camera view, used to choose the bowler on the first frame (default: auto).",
    )
    parser.add_argument("--output", help="Output MP4 path")
    parser.add_argument(
        "--pose-model", default=str(ROOT / "models" / "yolov8n-pose.pt"),
        help="Ultralytics COCO pose model path (default: models/yolov8n-pose.pt).",
    )
    parser.add_argument("--confidence", type=float, default=0.30,
                        help="Minimum keypoint confidence, from 0 to 1.")
    parser.add_argument("--det-confidence", type=float, default=0.20,
                        help="Minimum person-detection confidence, from 0 to 1.")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Pose inference size; larger may help small distant bowlers.")
    parser.add_argument("--slow-factor", type=float, default=1.0,
                        help="Playback slowdown (1 is original speed; 2 is half speed).")
    parser.add_argument("--phase-labels", action="store_true",
                        help="Overlay estimated run-up/delivery/follow-through and hand labels.")
    parser.add_argument("--bowling-arm", choices=("left", "right"), default="right",
                        help="Bowling-arm side for phase and non-bowling-hand annotations.")
    parser.add_argument("--caption-sequence", action="store_true",
                        help="Show fixed captions in sequence without linking them to tracked joints.")
    parser.add_argument("--caption-seconds", type=float, default=1.3,
                        help="Seconds to show each fixed caption (default: 1.3).")
    parser.add_argument("--caption-bold", action="store_true",
                        help="Use bold text for both the heading and explanation in callouts.")
    return parser.parse_args()


def choose_initial_person(boxes: np.ndarray, width: int, height: int,
                          view: str) -> int:
    """Select a likely bowler: center-weighted front-on, large box side-on."""
    areas = np.maximum(1.0, (boxes[:, 2] - boxes[:, 0]) *
                       (boxes[:, 3] - boxes[:, 1]))
    area_score = np.sqrt(areas / max(1.0, width * height))
    centers_x = (boxes[:, 0] + boxes[:, 2]) / 2.0
    centers_y = (boxes[:, 1] + boxes[:, 3]) / 2.0
    horizontal_offset = np.abs(centers_x - width / 2) / max(1.0, width)
    vertical_offset = np.abs(centers_y - height / 2) / max(1.0, height)
    if view == "side":
        scores = area_score - 0.15 * horizontal_offset
    else:  # front or auto
        scores = 1.2 * area_score - 1.8 * horizontal_offset - 0.15 * vertical_offset
    return int(np.argmax(scores))


def person_boxes(result) -> tuple[np.ndarray, np.ndarray | None]:
    if result.boxes is None or len(result.boxes) == 0:
        return np.empty((0, 4), dtype=float), None
    boxes = result.boxes.xyxy.cpu().numpy()
    ids = result.boxes.id
    ids_np = ids.int().cpu().numpy() if ids is not None else None
    return boxes, ids_np


def select_person(result, width: int, height: int, view: str,
                  target_id: int | None, previous_center: np.ndarray | None,
                  lost_frames: int) -> tuple[int | None, int | None, np.ndarray | None, int]:
    boxes, ids = person_boxes(result)
    if len(boxes) == 0:
        return None, target_id, previous_center, lost_frames + 1

    selected = None
    if target_id is not None and ids is not None:
        matches = np.flatnonzero(ids == target_id)
        if len(matches):
            selected = int(matches[0])

    if selected is None and previous_center is not None and lost_frames < 15:
        centers = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2,
                                   (boxes[:, 1] + boxes[:, 3]) / 2))
        distances = np.linalg.norm((centers - previous_center) /
                                   np.array([max(1, width), max(1, height)]), axis=1)
        # Keep the same person through brief detector/tracker ID changes.
        nearest = int(np.argmin(distances))
        if distances[nearest] < 0.16:
            selected = nearest

    if selected is None:
        selected = choose_initial_person(boxes, width, height,
                                         "front" if view == "auto" else view)

    center = np.array(((boxes[selected, 0] + boxes[selected, 2]) / 2,
                       (boxes[selected, 1] + boxes[selected, 3]) / 2), dtype=float)
    if ids is not None:
        target_id = int(ids[selected])
    return selected, target_id, center, 0


def draw_pose(frame: np.ndarray, points: np.ndarray, confidence: np.ndarray,
              threshold: float, review_points: set[int] | None = None) -> int:
    """Draw visible skeleton connections first, then joint dots on top."""
    radius = max(3, min(7, round(min(frame.shape[:2]) * 0.006)))
    line_width = max(1, min(3, round(min(frame.shape[:2]) * 0.0025)))
    drawn = 0
    line_layer = frame.copy()

    for start, end in SKELETON:
        if (start >= len(points) or end >= len(points)
                or confidence[start] < threshold or confidence[end] < threshold):
            continue
        x1, y1 = np.round(points[start]).astype(int)
        x2, y2 = np.round(points[end]).astype(int)
        if not (0 <= x1 < frame.shape[1] and 0 <= y1 < frame.shape[0]
                and 0 <= x2 < frame.shape[1] and 0 <= y2 < frame.shape[0]):
            continue
        cv2.line(line_layer, (int(x1), int(y1)), (int(x2), int(y2)),
                 (255, 255, 255), line_width, cv2.LINE_AA)

    # Blend only the skeleton layer so lines look lighter while joint dots stay crisp.
    cv2.addWeighted(line_layer, 0.42, frame, 0.58, 0, dst=frame)

    for index in POINTS:
        if index >= len(points) or confidence[index] < threshold:
            continue
        x, y = np.round(points[index]).astype(int)
        if not (0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]):
            continue
        color = ((30, 35, 245) if review_points and index in review_points else
                 (0, 230, 255) if index == HEAD else (
            (255, 150, 45) if index in LEFT_POINTS else (55, 235, 100)
        ))
        cv2.circle(frame, (int(x), int(y)), radius, color, -1, cv2.LINE_AA)
        drawn += 1
    return drawn


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return the 2-D angle ABC in degrees, or NaN for a degenerate pose."""
    ba = a - b
    bc = c - b
    denominator = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denominator < 1e-6:
        return math.nan
    cosine = float(np.clip(np.dot(ba, bc) / denominator, -1.0, 1.0))
    return float(math.degrees(math.acos(cosine)))


def pose_metrics(points: np.ndarray, confidence: np.ndarray, threshold: float,
                 view: str) -> dict[str, float]:
    """Calculate interpretable 2-D movement proxies; no injury classification."""
    missing = math.nan

    def visible(index: int) -> bool:
        return (index < len(points) and index < len(confidence)
                and confidence[index] >= threshold
                and np.isfinite(points[index]).all())

    def midpoint(a: int, b: int) -> np.ndarray | None:
        return (0.5 * (points[a] + points[b])
                if visible(a) and visible(b) else None)

    shoulder_mid = midpoint(5, 6)
    hip_mid = midpoint(11, 12)
    torso_len = (float(np.linalg.norm(shoulder_mid - hip_mid))
                 if shoulder_mid is not None and hip_mid is not None else 0.0)
    shoulder_width = (float(np.linalg.norm(points[5] - points[6]))
                      if visible(5) and visible(6) else 0.0)
    hip_width = (float(np.linalg.norm(points[11] - points[12]))
                 if visible(11) and visible(12) else 0.0)

    trunk_tilt = missing
    head_offset = missing
    if torso_len > 1e-6 and shoulder_mid is not None and hip_mid is not None:
        # Signed 2-D lean relative to image vertical; sign is image-left/right.
        delta = shoulder_mid - hip_mid
        trunk_tilt = float(math.degrees(math.atan2(delta[0], -delta[1])))
        if visible(0):
            head_offset = float((points[0, 0] - hip_mid[0]) / torso_len)

    shoulder_tilt = missing
    if view == "front" and visible(5) and visible(6):
        raw = math.degrees(math.atan2(points[6, 1] - points[5, 1],
                                      points[6, 0] - points[5, 0]))
        shoulder_tilt = float((raw + 90.0) % 180.0 - 90.0)
    pelvis_tilt = missing
    if view == "front" and visible(11) and visible(12):
        raw = math.degrees(math.atan2(points[12, 1] - points[11, 1],
                                      points[12, 0] - points[11, 0]))
        pelvis_tilt = float((raw + 90.0) % 180.0 - 90.0)

    def knee_alignment(hip: int, knee: int, ankle: int) -> float:
        if not all(visible(i) for i in (hip, knee, ankle)):
            return missing
        axis = points[ankle] - points[hip]
        length = float(np.linalg.norm(axis))
        if length < 1e-6:
            return missing
        # Signed perpendicular knee offset from the hip-to-ankle line,
        # normalized by that leg's projected length.
        offset = axis[0] * (points[knee, 1] - points[hip, 1]) - axis[1] * (
            points[knee, 0] - points[hip, 0]
        )
        return float(offset / length)

    def knee_flexion(hip: int, knee: int, ankle: int) -> float:
        if not all(visible(i) for i in (hip, knee, ankle)):
            return missing
        return float(180.0 - joint_angle(points[hip], points[knee], points[ankle]))

    def elbow_angle(shoulder: int, elbow: int, wrist: int) -> float:
        if not all(visible(i) for i in (shoulder, elbow, wrist)):
            return missing
        return joint_angle(points[shoulder], points[elbow], points[wrist])

    stance_width = missing
    if view == "front" and visible(15) and visible(16) and hip_width > 1e-6:
        stance_width = float(np.linalg.norm(points[15] - points[16]) / hip_width)

    return {
        "trunk_tilt_2d_deg": trunk_tilt,
        "shoulder_line_tilt_deg": shoulder_tilt,
        "pelvis_line_tilt_deg": pelvis_tilt,
        "head_offset_from_hip_center_torso_lengths": head_offset,
        "left_knee_alignment_offset_leg_lengths_front_view": (
            knee_alignment(11, 13, 15) if view == "front" else missing
        ),
        "right_knee_alignment_offset_leg_lengths_front_view": (
            knee_alignment(12, 14, 16) if view == "front" else missing
        ),
        "left_knee_flexion_2d_deg_side_view": (
            knee_flexion(11, 13, 15) if view == "side" else missing
        ),
        "right_knee_flexion_2d_deg_side_view": (
            knee_flexion(12, 14, 16) if view == "side" else missing
        ),
        "left_elbow_angle_2d_deg_side_view": (
            elbow_angle(5, 7, 9) if view == "side" else missing
        ),
        "right_elbow_angle_2d_deg_side_view": (
            elbow_angle(6, 8, 10) if view == "side" else missing
        ),
        "ankle_stance_width_hip_widths": stance_width,
    }


def draw_metrics_panel(frame: np.ndarray, metrics: dict[str, float], view: str,
                       phase: str | None = None) -> None:
    """Show compact per-frame 2-D measurements without a risk verdict."""
    def fmt(key: str, suffix: str = "", decimals: int = 1,
            signed: bool = False) -> str:
        value = metrics.get(key, math.nan)
        if not math.isfinite(value):
            return "--"
        pattern = f"{{:{'+' if signed else ''}.{decimals}f}}"
        return pattern.format(value) + suffix

    if view == "side":
        rows = [
            f"TRUNK TILT       {fmt('trunk_tilt_2d_deg', ' deg', signed=True)}",
            f"HEAD SHIFT       {fmt('head_offset_from_hip_center_torso_lengths', ' torso', 2, True)}",
            "KNEE BEND L/R    "
            f"{fmt('left_knee_flexion_2d_deg_side_view', ' deg')} / "
            f"{fmt('right_knee_flexion_2d_deg_side_view', ' deg')}",
            "ELBOW ANGLE L/R  "
            f"{fmt('left_elbow_angle_2d_deg_side_view', ' deg')} / "
            f"{fmt('right_elbow_angle_2d_deg_side_view', ' deg')}",
        ]
    else:
        rows = [
            f"TRUNK LEAN       {fmt('trunk_tilt_2d_deg', ' deg', signed=True)}",
            f"SHOULDER TILT    {fmt('shoulder_line_tilt_deg', ' deg', signed=True)}",
            f"HIP LINE TILT    {fmt('pelvis_line_tilt_deg', ' deg', signed=True)}",
            f"HEAD SHIFT       {fmt('head_offset_from_hip_center_torso_lengths', ' torso', 2, True)}",
            "KNEE OFFSET L/R  "
            f"{fmt('left_knee_alignment_offset_leg_lengths_front_view', '', 2, True)} / "
            f"{fmt('right_knee_alignment_offset_leg_lengths_front_view', '', 2, True)}",
            f"STANCE / HIP     {fmt('ankle_stance_width_hip_widths', 'x', 2)}",
        ]
    if phase:
        rows.insert(0, f"ACTION PHASE (EST.)  {phase}")
    height, width = frame.shape[:2]
    margin = max(8, round(min(width, height) * 0.018))
    font_scale = max(0.38, min(0.68, width / 900.0))
    thickness = max(1, round(font_scale * 1.5))
    line_height = max(17, round(font_scale * 34))
    font = cv2.FONT_HERSHEY_SIMPLEX
    sizes = [cv2.getTextSize(row, font, font_scale, thickness)[0] for row in rows]
    panel_width = min(width - 2 * margin,
                      max(size[0] for size in sizes) + 2 * margin)
    panel_height = len(rows) * line_height + 2 * margin
    x1, y1 = margin, margin
    x2, y2 = min(width - margin, x1 + panel_width), min(height - margin, y1 + panel_height)
    if x2 <= x1 or y2 <= y1:
        return
    layer = frame.copy()
    cv2.rectangle(layer, (x1, y1), (x2, y2), (12, 18, 28), -1)
    cv2.addWeighted(layer, 0.68, frame, 0.32, 0, dst=frame)
    baseline = y1 + margin + line_height - max(2, round(font_scale * 7))
    for row in rows:
        cv2.putText(frame, row, (x1 + margin, baseline), font, font_scale,
                    (240, 245, 250), thickness, cv2.LINE_AA)
        baseline += line_height


REVIEW_METRICS = {
    "trunk_tilt_2d_deg": (10.0, (5, 6, 11, 12)),
    "shoulder_line_tilt_deg": (10.0, (5, 6)),
    "pelvis_line_tilt_deg": (10.0, (11, 12)),
    "head_offset_from_hip_center_torso_lengths": (0.12, (0,)),
    "left_knee_alignment_offset_leg_lengths_front_view": (0.12, (13,)),
    "right_knee_alignment_offset_leg_lengths_front_view": (0.12, (14,)),
    "left_knee_flexion_2d_deg_side_view": (12.0, (13,)),
    "right_knee_flexion_2d_deg_side_view": (12.0, (14,)),
    "left_elbow_angle_2d_deg_side_view": (15.0, (7,)),
    "right_elbow_angle_2d_deg_side_view": (15.0, (8,)),
    "ankle_stance_width_hip_widths": (0.15, (15, 16)),
}


def find_review_outliers(metric_rows: list[dict[str, float]]) -> list[set[int]]:
    """Flag persistent per-clip robust outliers; these are visual review cues only."""
    frame_metrics: list[set[str]] = [set() for _ in metric_rows]
    for metric, (floor, _) in REVIEW_METRICS.items():
        indices = [i for i, row in enumerate(metric_rows)
                   if math.isfinite(row.get(metric, math.nan))]
        if len(indices) < 8:
            continue
        values = np.asarray([metric_rows[i][metric] for i in indices], dtype=float)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        threshold = max(floor, 3.5 * 1.4826 * mad)
        for i, value in zip(indices, values):
            if abs(float(value) - median) > threshold:
                frame_metrics[i].add(metric)

    # Suppress one-frame detector jitter: require a neighbor, unless the deviation
    # is exceptionally large (more than twice the robust threshold).
    persistent: list[set[str]] = [set() for _ in metric_rows]
    for metric, (floor, _) in REVIEW_METRICS.items():
        indices = [i for i, row in enumerate(metric_rows)
                   if math.isfinite(row.get(metric, math.nan))]
        if len(indices) < 8:
            continue
        values = np.asarray([metric_rows[i][metric] for i in indices], dtype=float)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        threshold = max(floor, 3.5 * 1.4826 * mad)
        raw = {i for i in indices
               if abs(metric_rows[i][metric] - median) > threshold}
        for i in raw:
            neighbors = sum(j in raw for j in range(max(0, i - 2), min(len(metric_rows), i + 3)))
            extreme = abs(metric_rows[i][metric] - median) > 2.0 * threshold
            if neighbors >= 2 or extreme:
                persistent[i].add(metric)

    review_points: list[set[int]] = [set() for _ in metric_rows]
    for i, metrics in enumerate(persistent):
        for metric in metrics:
            review_points[i].update(REVIEW_METRICS[metric][1])
    return review_points


def draw_review_badge(frame: np.ndarray) -> None:
    text = "2-D OUTLIER - REVIEW"
    scale = max(0.42, min(0.68, frame.shape[1] / 900.0))
    thickness = max(1, round(scale * 1.8))
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                                         scale, thickness)
    x, y = 12, max(th + 10, frame.shape[0] - 18)
    cv2.rectangle(frame, (x - 6, y - th - 7), (x + tw + 8, y + baseline + 5),
                  (25, 25, 180), -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), thickness, cv2.LINE_AA)


def draw_hand_labels(frame: np.ndarray, points: np.ndarray,
                     confidence: np.ndarray, threshold: float,
                     bowling_arm: str) -> None:
    """Label the estimated bowling and non-bowling wrists."""
    bowling_wrist = 9 if bowling_arm == "left" else 10
    non_bowling_wrist = 10 if bowling_arm == "left" else 9
    labels = ((bowling_wrist, "BOWLING HAND", (55, 230, 130)),
              (non_bowling_wrist, "NON-BOWLING HAND", (40, 200, 255)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.38, min(0.62, frame.shape[1] / 1000.0))
    thickness = max(1, round(scale * 1.5))
    for index, label, color in labels:
        if index >= len(points) or confidence[index] < threshold:
            continue
        x, y = np.round(points[index]).astype(int)
        text_size = cv2.getTextSize(label, font, scale, thickness)[0]
        tx = min(max(3, int(x + 8)), max(3, frame.shape[1] - text_size[0] - 4))
        ty = min(max(text_size[1] + 4, int(y - 8)), frame.shape[0] - 4)
        cv2.putText(frame, label, (tx, ty), font, scale, (5, 10, 15),
                    thickness + 2, cv2.LINE_AA)
        cv2.putText(frame, label, (tx, ty), font, scale, color,
                    thickness, cv2.LINE_AA)


def draw_sequence_caption(frame: np.ndarray, title: str, description: str,
                          target_point: np.ndarray | None = None,
                          opacity: float = 1.0,
                          bold_text: bool = False) -> None:
    """Draw fixed white callout text and optionally point to a tracked landmark."""
    h, w = frame.shape[:2]
    layer = frame.copy()
    title_font = cv2.FONT_HERSHEY_DUPLEX
    body_font = cv2.FONT_HERSHEY_DUPLEX if bold_text else cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.42, min(0.72, w / 760.0))
    title_scale = scale * 1.18
    title_thickness = max(1, round(title_scale * 2.0))
    body_thickness = max(1, round(scale * (1.8 if bold_text else 1.15)))
    x = max(14, round(w * 0.055))
    max_text_w = int(w * 0.74)
    words = description.split()
    body_lines = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        width = cv2.getTextSize(candidate, body_font, scale, body_thickness)[0][0]
        if current and width > max_text_w:
            body_lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        body_lines.append(current)
    title_w, title_h = cv2.getTextSize(title, title_font, title_scale,
                                       title_thickness)[0]
    body_sizes = [cv2.getTextSize(line, body_font, scale, body_thickness)[0]
                  for line in body_lines]
    text_w = max(title_w, *(size[0] for size in body_sizes))
    line_h = max(17, round(scale * 32))
    y = max(30, round(h * 0.06))
    baseline = y + title_h
    cv2.putText(layer, title, (x, baseline), title_font, title_scale,
                (5, 8, 12), title_thickness + 3, cv2.LINE_AA)
    cv2.putText(layer, title, (x, baseline), title_font, title_scale,
                (255, 255, 255), title_thickness, cv2.LINE_AA)
    baseline += max(4, round(scale * 9)) + line_h
    for line in body_lines:
        cv2.putText(layer, line, (x, baseline), body_font, scale,
                    (5, 8, 12), body_thickness + 2, cv2.LINE_AA)
        cv2.putText(layer, line, (x, baseline), body_font, scale,
                    (255, 255, 255), body_thickness, cv2.LINE_AA)
        baseline += line_h
    if target_point is not None and np.isfinite(target_point).all():
        tx, ty = np.round(target_point).astype(int)
        tx = int(np.clip(tx, 0, w - 1))
        ty = int(np.clip(ty, 0, h - 1))
        start = (min(w - 8, x + text_w + max(12, round(w * 0.035))),
                 min(h - 8, baseline + max(4, round(scale * 6))))
        elbow = (start[0], ty)
        line_width = max(1, round(scale * 1.8))
        cv2.line(layer, start, elbow, (5, 8, 12), line_width + 2, cv2.LINE_AA)
        cv2.line(layer, elbow, (tx, ty), (5, 8, 12), line_width + 2, cv2.LINE_AA)
        cv2.line(layer, start, elbow, (255, 255, 255), line_width, cv2.LINE_AA)
        cv2.line(layer, elbow, (tx, ty), (255, 255, 255), line_width, cv2.LINE_AA)
        cv2.circle(layer, (tx, ty), max(3, line_width + 1), (5, 8, 12), -1, cv2.LINE_AA)
        cv2.circle(layer, (tx, ty), max(2, line_width), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.addWeighted(layer, float(np.clip(opacity, 0.0, 1.0)),
                    frame, 1.0 - float(np.clip(opacity, 0.0, 1.0)),
                    0, dst=frame)


def update_action_phase(phase: str, points: np.ndarray, confidence: np.ndarray,
                        threshold: float, bowling_arm: str,
                        raised_count: int, lowered_count: int,
                        peak_wrist_y: float) -> tuple[str, int, int, float]:
    """Rough arm-position phase cues; these are labels for review, not events."""
    shoulder = 5 if bowling_arm == "left" else 6
    wrist = 9 if bowling_arm == "left" else 10
    if (max(shoulder, wrist) >= len(points)
            or confidence[shoulder] < threshold
            or confidence[wrist] < threshold):
        return phase, raised_count, lowered_count, peak_wrist_y
    shoulder_y = float(points[shoulder, 1])
    wrist_y = float(points[wrist, 1])
    above_shoulder = wrist_y < shoulder_y - 6
    below_shoulder = wrist_y > shoulder_y + 10

    if phase == "RUN-UP":
        raised_count = raised_count + 1 if above_shoulder else 0
        if raised_count >= 2:
            phase = "DELIVERY STRIDE"
            peak_wrist_y = wrist_y
            lowered_count = 0
    elif phase == "DELIVERY STRIDE":
        peak_wrist_y = min(peak_wrist_y, wrist_y)
        lowered_count = lowered_count + 1 if below_shoulder else 0
        if lowered_count >= 3 and wrist_y > peak_wrist_y + 10:
            phase = "FOLLOW-THROUGH"
    return phase, raised_count, lowered_count, peak_wrist_y


def main() -> int:
    args = args_parser()
    if not 0 <= args.confidence <= 1 or not 0 <= args.det_confidence <= 1:
        raise SystemExit("Confidence thresholds must be between 0 and 1.")
    if args.slow_factor < 1:
        raise SystemExit("--slow-factor must be 1 or greater.")
    if args.caption_seconds <= 0:
        raise SystemExit("--caption-seconds must be greater than zero.")

    source = Path(args.video).expanduser().resolve()
    if not source.is_file():
        raise SystemExit(f"Input video not found: {source}")
    output = Path(args.output).expanduser().resolve() if args.output else (
        Path("output") / f"{source.stem}_bowling_pose.mp4"
    ).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if np.isfinite(fps) and fps > 0 else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        cap.release()
        raise SystemExit("Video has invalid dimensions.")

    model = YOLO(args.pose_model)
    target_id = None
    previous_center = None
    lost_frames = 0
    frame_index = 0
    visible_markers = 0
    records: list[dict] = []
    action_phase = "RUN-UP"
    raised_count = lowered_count = 0
    peak_wrist_y = float("inf")
    try:
        # First pass runs pose inference and stores only keypoints/metrics, not frames.
        while True:
            ok, _frame = cap.read()
            if not ok:
                break
            result = model.track(
                _frame, persist=True, tracker="bytetrack.yaml",
                imgsz=args.imgsz, conf=args.det_confidence,
                verbose=False,
            )[0]
            selected, target_id, previous_center, lost_frames = select_person(
                result, width, height, args.view, target_id,
                previous_center, lost_frames,
            )
            metrics = pose_metrics(np.empty((0, 2)), np.empty(0),
                                   args.confidence, args.view)
            keypoints = np.empty((0, 2), dtype=float)
            confidence = np.empty(0, dtype=float)
            if selected is not None and result.keypoints is not None:
                keypoints = result.keypoints.xy[selected].cpu().numpy()
                if result.keypoints.conf is not None:
                    confidence = result.keypoints.conf[selected].cpu().numpy()
                else:
                    confidence = np.ones(len(keypoints), dtype=float)
                metrics = pose_metrics(keypoints, confidence, args.confidence,
                                       args.view)
                if args.phase_labels and not args.caption_sequence:
                    action_phase, raised_count, lowered_count, peak_wrist_y = update_action_phase(
                        action_phase, keypoints, confidence, args.confidence,
                        args.bowling_arm, raised_count, lowered_count,
                        peak_wrist_y,
                    )
            records.append({"points": keypoints, "confidence": confidence,
                            "metrics": metrics, "phase": action_phase,
                            "selected": selected is not None})
            frame_index += 1
            if frame_index % 60 == 0 or (total > 0 and frame_index == total):
                print(f"Analyzed {frame_index}/{total or '?'} frames for pose review.", flush=True)
    finally:
        cap.release()

    if not records:
        raise SystemExit("No frames could be read from the input video.")
    review_points = find_review_outliers([record["metrics"] for record in records])
    review_frames = sum(bool(points) for points in review_points)
    print(f"Unusual 2-D pose estimates flagged for review: {review_frames} frames.", flush=True)

    cap = cv2.VideoCapture(str(source))
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"),
        fps / args.slow_factor, (width, height),
    )
    if not cap.isOpened() or not writer.isOpened():
        cap.release()
        writer.release()
        raise SystemExit(f"Could not reopen input or create output video: {output}")
    previous_caption_index = -1
    smoothed_caption_target: np.ndarray | None = None
    missing_caption_target_frames = 0
    rendered = 0
    try:
        for idx, record in enumerate(records):
            ok, frame = cap.read()
            if not ok:
                break
            keypoints = record["points"]
            confidence = record["confidence"]
            metrics = record["metrics"]
            if record["selected"]:
                visible_markers += draw_pose(frame, keypoints, confidence,
                                             args.confidence, review_points[idx])
                if args.phase_labels and not args.caption_sequence:
                    draw_hand_labels(frame, keypoints, confidence,
                                     args.confidence, args.bowling_arm)
            if review_points[idx]:
                draw_review_badge(frame)
            if args.caption_sequence:
                caption_index = int(idx / (fps * args.caption_seconds))
                if caption_index < len(SEQUENCE_CAPTIONS):
                    title, description, target_kind = SEQUENCE_CAPTIONS[caption_index]
                    target_point = None
                    if record["selected"]:
                        bowling_wrist = 9 if args.bowling_arm == "left" else 10
                        non_bowling_wrist = 10 if args.bowling_arm == "left" else 9
                        target_idx = (11 if target_kind == "body" else
                                      bowling_wrist if target_kind == "bowling" else
                                      non_bowling_wrist)
                        if (target_kind == "body" and len(keypoints) > 12
                                and confidence[11] >= args.confidence
                                and confidence[12] >= args.confidence):
                            target_point = (keypoints[11] + keypoints[12]) / 2
                        elif (target_kind != "body" and target_idx < len(keypoints)
                              and confidence[target_idx] >= args.confidence):
                            target_point = keypoints[target_idx]
                    if caption_index != previous_caption_index:
                        smoothed_caption_target = None
                        missing_caption_target_frames = 0
                    if target_point is not None:
                        target_point = np.asarray(target_point, dtype=float)
                        smoothed_caption_target = (
                            target_point.copy() if smoothed_caption_target is None else
                            0.28 * target_point + 0.72 * smoothed_caption_target
                        )
                        missing_caption_target_frames = 0
                    elif smoothed_caption_target is not None and missing_caption_target_frames < 4:
                        missing_caption_target_frames += 1
                        target_point = smoothed_caption_target
                    else:
                        smoothed_caption_target = None
                    period_frames = max(1, round(fps * args.caption_seconds))
                    within_caption = idx % period_frames
                    fade_frames = max(1, round(fps * 0.16))
                    opacity = min(1.0, (within_caption + 1) / fade_frames,
                                  (period_frames - within_caption) / fade_frames)
                    draw_sequence_caption(frame, title, description,
                                          smoothed_caption_target, opacity,
                                          args.caption_bold)
                    previous_caption_index = caption_index
            else:
                draw_metrics_panel(frame, metrics, args.view,
                                   record["phase"] if args.phase_labels else None)
            writer.write(frame)
            rendered += 1
            if rendered % 120 == 0 or rendered == len(records):
                print(f"Rendered {rendered}/{len(records)} frames.", flush=True)
    finally:
        cap.release()
        writer.release()

    print(f"Saved bowling pose video with joint connections: {output}")
    print("Markers are 2-D pose estimates; visibility and precision depend on the view and clip quality.")
    print("Red markers flag unusual per-clip 2-D estimates for review; they are not injury-risk diagnoses.")
    if visible_markers == 0:
        print("No requested keypoints were visible. Try a clearer, full-body clip or increase --imgsz.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

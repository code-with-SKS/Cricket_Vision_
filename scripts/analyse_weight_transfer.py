"""Create a pose-based batting balance visualization from a video.

The displayed front/back percentages are a 2-D body-position proxy between
the detected ankles. They are not measured ground-reaction forces or true
weight percentages. A side-on/full-body camera view gives the most useful
estimate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


SKELETON = (
    # Ultralytics YOLO pose uses the 17 COCO keypoints:
    # shoulders 5/6, hips 11/12, knees 13/14, ankles 15/16.
    (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)


def draw_pose(frame: np.ndarray, points: np.ndarray, conf: np.ndarray,
              threshold: float) -> None:
    """Draw visible COCO pose points and their connecting limbs."""
    for a, b in SKELETON:
        if conf[a] >= threshold and conf[b] >= threshold:
            p1 = tuple(np.round(points[a]).astype(int))
            p2 = tuple(np.round(points[b]).astype(int))
            cv2.line(frame, p1, p2, (255, 210, 30), 3, cv2.LINE_AA)
    for i, point in enumerate(points):
        if conf[i] >= threshold:
            cv2.circle(frame, tuple(np.round(point).astype(int)), 4,
                       (40, 235, 255), -1, cv2.LINE_AA)


def balance_proxy(points: np.ndarray, conf: np.ndarray, threshold: float,
                  front_side: str) -> float | None:
    """Return estimated front-side support-position percentage [0, 100].

    This is the projection of the hip midpoint onto the line between ankle
    centers. It describes body position only and must not be read as force.
    """
    # COCO order: left/right hip 11/12, knee 13/14, ankle 15/16.
    required = (11, 12, 15, 16)
    if any(conf[i] < threshold for i in required):
        return None
    hip_mid = (points[11] + points[12]) / 2.0
    left_ankle, right_ankle = points[15], points[16]
    front_ankle = left_ankle if front_side == "left" else right_ankle
    back_ankle = right_ankle if front_side == "left" else left_ankle
    axis = front_ankle - back_ankle
    denom = float(np.dot(axis, axis))
    if denom < 25.0:
        return None
    # Projection 0 means hips over the back ankle; 1 means over the front.
    ratio = float(np.dot(hip_mid - back_ankle, axis) / denom)
    return float(np.clip(ratio, 0.0, 1.0) * 100.0)


def draw_gauge(frame: np.ndarray, front_pct: float | None,
               smooth_pct: float | None, front_side: str) -> None:
    h, w = frame.shape[:2]
    panel_h = max(88, int(h * 0.14))
    top = h - panel_h
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, top), (w, h), (8, 14, 23), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    scale = max(0.65, min(1.2, w / 1280))
    font = cv2.FONT_HERSHEY_SIMPLEX
    title = "BATTER BALANCE ESTIMATE (2-D POSE PROXY)"
    cv2.putText(frame, title, (int(24 * scale), top + int(28 * scale)),
                font, 0.65 * scale, (255, 255, 255), 2, cv2.LINE_AA)

    bar_x = int(w * 0.23)
    bar_w = int(w * 0.54)
    bar_y = top + int(47 * scale)
    bar_h = max(12, int(18 * scale))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (65, 72, 85), -1)
    if smooth_pct is not None:
        back_pct = 100.0 - smooth_pct
        split = int(bar_w * back_pct / 100.0)
        # Back proxy is shown on the left; front proxy fills the remainder.
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + split, bar_y + bar_h),
                      (35, 164, 230), -1)
        cv2.rectangle(frame, (bar_x + split, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      (55, 190, 125), -1)
        front_text = f"FRONT ({front_side.upper()} LEG)  {smooth_pct:.0f}%"
        back_text = f"BACK  {back_pct:.0f}%"
        cv2.putText(frame, back_text, (int(24 * scale), bar_y + int(17 * scale)),
                    font, 0.56 * scale, (255, 255, 255), 2, cv2.LINE_AA)
        text_size = cv2.getTextSize(front_text, font, 0.56 * scale, 2)[0]
        cv2.putText(frame, front_text, (w - text_size[0] - int(24 * scale),
                                       bar_y + int(17 * scale)),
                    font, 0.56 * scale, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "FEET NOT CLEAR - ESTIMATE UNAVAILABLE",
                    (bar_x, bar_y + int(17 * scale)), font, 0.55 * scale,
                    (180, 200, 220), 2, cv2.LINE_AA)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overlay a pose-based front/back balance proxy on batting video."
    )
    parser.add_argument(
        "video", nargs="?",
        default="videos/virat_cover_drive_action.mp4",
        help="Short input clip; the full clip is retained and slowed down.",
    )
    parser.add_argument("--output", help="Output MP4 path (default: output/<input>_weight_transfer_slowmo.mp4).")
    parser.add_argument("--slow-factor", type=float, default=3.0,
                        help="Slow-motion factor; 3 means one-third playback speed.")
    parser.add_argument("--pose-model", default=str(ROOT / "models" / "yolov8n-pose.pt"),
                        help="Ultralytics pose checkpoint; downloads automatically if missing.")
    parser.add_argument("--batter", choices=("right", "left"), default="right",
                        help="Batter handedness. Right-handed: left leg is front; left-handed: right leg is front.")
    parser.add_argument("--confidence", type=float, default=0.35,
                        help="Minimum keypoint confidence (0 to 1).")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Pose inference image size; lower is faster, higher may help small subjects.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.slow_factor < 1:
        raise SystemExit("--slow-factor must be 1 or greater.")
    source = Path(args.video).expanduser().resolve()
    if not source.is_file():
        raise SystemExit(f"Input video not found: {source}")
    output = Path(args.output).expanduser().resolve() if args.output else (
        Path("output") / f"{source.stem}_weight_transfer_slowmo.mp4"
    ).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if np.isfinite(fps) and fps > 0 else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise SystemExit("Video has invalid dimensions.")

    model = YOLO(args.pose_model)

    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps / args.slow_factor, (width, height))
    if not writer.isOpened():
        cap.release()
        raise SystemExit(f"Could not create output video: {output}")

    front_side = "left" if args.batter == "right" else "right"
    smooth_pct: float | None = None
    valid_frames = 0
    frame_idx = 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = model.predict(frame, imgsz=args.imgsz, conf=0.25,
                                   verbose=False, device=None)[0]
            estimate = None
            if result.keypoints is not None and len(result.keypoints.xy) > 0:
                # Choose the detected person with the largest box, usually the batter.
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    person_idx = int(np.argmax((boxes[:, 2] - boxes[:, 0]) *
                                               (boxes[:, 3] - boxes[:, 1])))
                else:
                    person_idx = 0
                points = result.keypoints.xy[person_idx].cpu().numpy()
                if result.keypoints.conf is not None:
                    confidences = result.keypoints.conf[person_idx].cpu().numpy()
                else:
                    confidences = np.ones(len(points), dtype=float)
                draw_pose(frame, points, confidences, args.confidence)
                estimate = balance_proxy(points, confidences, args.confidence,
                                         front_side)
            if estimate is not None:
                smooth_pct = estimate if smooth_pct is None else (0.75 * smooth_pct + 0.25 * estimate)
                valid_frames += 1
            draw_gauge(frame, estimate, smooth_pct, front_side)
            writer.write(frame)
            frame_idx += 1
            if frame_idx % 30 == 0 or (total > 0 and frame_idx == total):
                print(f"Processed {frame_idx}/{total or '?'} clip frames; pose estimates: {valid_frames}")
    finally:
        cap.release()
        writer.release()

    print(f"Saved: {output}")
    print("Note: gauge is a 2-D pose/body-position proxy, not measured force or actual weight.")
    if valid_frames == 0:
        print("No frames had both ankles and hips confidently visible. Use a clear, full-body side view.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

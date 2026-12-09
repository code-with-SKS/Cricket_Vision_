"""Create an annotated, approximate 2-D bowling-elbow angle video."""
from __future__ import annotations

import argparse
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def angle_at_joint(shoulder: np.ndarray, elbow: np.ndarray,
                   wrist: np.ndarray) -> float:
    a, b = shoulder - elbow, wrist - elbow
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-6:
        return math.nan
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) / denom, -1, 1))))


def draw_speed_gauge(frame: np.ndarray, speed_kmh: float) -> None:
    """Draw a compact speed readout without a decorative fan."""
    h, w = frame.shape[:2]
    scale = min(w / 640.0, h / 360.0)
    scale = max(0.55, min(1.35, scale))
    card_w, card_h = int(132 * scale), int(82 * scale)
    x1, y1 = int(w * 0.025), int(h * 0.20)
    x2, y2 = min(w - 4, x1 + card_w), min(h - 4, y1 + card_h)
    layer = frame.copy()
    cv2.rectangle(layer, (x1, y1), (x2, y2), (15, 45, 20), -1)
    cv2.rectangle(layer, (x1, y1), (x2, y2), (140, 175, 145), 1, cv2.LINE_AA)
    cv2.addWeighted(layer, 0.82, frame, 0.18, 0, dst=frame)
    font = cv2.FONT_HERSHEY_SIMPLEX
    s = max(0.38, 0.47 * scale)
    cv2.putText(frame, "Bowler", (x1 + 7, y1 + int(21 * scale)), font, s,
                (245, 250, 245), 1, cv2.LINE_AA)
    value = f"{speed_kmh:.0f}" if math.isfinite(speed_kmh) else "--"
    cv2.putText(frame, value, (x1 + 7, y1 + int(54 * scale)), font,
                max(0.55, 0.78 * scale), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "km/h", (x1 + 7, y1 + int(72 * scale)), font,
                max(0.32, 0.39 * scale), (220, 230, 220), 1, cv2.LINE_AA)


def draw_elbow_fan(frame: np.ndarray, elbow_xy: tuple[int, int],
                   arm_direction: float, body_height: float) -> None:
    """Draw a translucent arc anchored to the elbow, so it follows the joint."""
    h, w = frame.shape[:2]
    radius = int(np.clip(body_height * 0.34, min(h, w) * 0.10, min(h, w) * 0.30))
    cx, cy = elbow_xy
    # Keep an open fan behind/around the arm instead of a full halo around the bowler.
    start = arm_direction - math.radians(145)
    finish = arm_direction + math.radians(35)
    overlay = frame.copy()
    arc = []
    count = 40
    for i in range(count + 1):
        theta = start + (finish - start) * i / count
        p = (int(cx + radius * math.cos(theta)), int(cy + radius * math.sin(theta)))
        arc.append(p)
        if i % 2 == 0:
            cv2.line(overlay, (cx, cy), p, (235, 220, 220), 1, cv2.LINE_AA)
        if i % 2 == 0:
            t = i / count
            if t < 0.5:
                u = t * 2
                col = (0, int(128 * u), 255)
            else:
                u = (t - 0.5) * 2
                col = (0, int(128 + 127*u), 255)
            cv2.circle(overlay, p, max(1, round(min(h, w) * 0.003)), col, -1, cv2.LINE_AA)
    for i in range(1, len(arc)):
        t = i / (len(arc) - 1)
        if t < 0.5:
            u = t * 2
            col = (0, int(128 * u), 255)
        else:
            u = (t - 0.5) * 2
            col = (0, int(128 + 127*u), 255)
        cv2.line(overlay, arc[i - 1], arc[i], col,
                 max(2, round(min(h, w) * 0.006)), cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.48, frame, 0.52, 0, dst=frame)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", default="videos/bumrah.mp4")
    parser.add_argument("--output", default="output/bumrah_elbow_estimate.mp4")
    parser.add_argument("--arm", choices=("left", "right"), default="right")
    parser.add_argument("--slow-factor", type=float, default=1.0)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    if args.slow_factor < 1:
        raise SystemExit("--slow-factor must be at least 1")

    source, output = Path(args.video).resolve(), Path(args.output).resolve()
    if not source.is_file():
        raise SystemExit(f"Video not found: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if math.isfinite(fps) and fps > 0 else 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps / args.slow_factor, (width, height))
    if not writer.isOpened():
        cap.release()
        raise SystemExit(f"Could not create output: {output}")

    model = YOLO(Path(__file__).resolve().parents[1] / "models" / "yolov8n-pose.pt")
    shoulder, elbow, wrist = ((5, 7, 9) if args.arm == "left" else (6, 8, 10))
    index = 0
    center_history: deque[tuple[float, float, float]] = deque(maxlen=max(5, round(fps * 0.3)))
    speed_kmh = math.nan
    peak_speed_kmh = math.nan
    runup_elbow_points: list[tuple[int, int]] = []
    above_shoulder_frames = 0
    runup_complete = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                 imgsz=args.imgsz, conf=0.2, verbose=False)[0]
            angle = math.nan
            person_height = math.nan
            bowler_center = None
            if result.keypoints is not None and len(result.keypoints.xy):
                boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else None
                person = int(np.argmax((boxes[:, 2] - boxes[:, 0]) *
                                       (boxes[:, 3] - boxes[:, 1]))) if boxes is not None else 0
                if boxes is not None:
                    person_height = float(boxes[person, 3] - boxes[person, 1])
                    bowler_center = ((float(boxes[person, 0]) + float(boxes[person, 2])) / 2,
                                     (float(boxes[person, 1]) + float(boxes[person, 3])) / 2)
                pts = result.keypoints.xy[person].cpu().numpy()
                conf = (result.keypoints.conf[person].cpu().numpy()
                        if result.keypoints.conf is not None else np.ones(len(pts)))
                ids = (shoulder, elbow, wrist)
                if all(i < len(pts) and conf[i] >= 0.2 for i in ids):
                    p1, p2, p3 = (tuple(np.round(pts[i]).astype(int)) for i in ids)
                    angle = angle_at_joint(pts[shoulder], pts[elbow], pts[wrist])
                    upper_direction = math.atan2(pts[wrist, 1] - pts[elbow, 1],
                                                 pts[wrist, 0] - pts[elbow, 0])
                    draw_elbow_fan(frame, p2, upper_direction, person_height)
                    cv2.line(frame, p1, p2, (255, 255, 255), 3, cv2.LINE_AA)
                    cv2.line(frame, p2, p3, (255, 255, 255), 3, cv2.LINE_AA)
                    cv2.circle(frame, p2, max(11, round(height * 0.018)),
                               (125, 55, 160), -1, cv2.LINE_AA)
                    cv2.circle(frame, p2, max(8, round(height * 0.012)),
                               (235, 185, 70), -1, cv2.LINE_AA)
                    cv2.circle(frame, p2, max(13, round(height * 0.022)),
                               (210, 110, 180), 2, cv2.LINE_AA)
                    if not runup_complete:
                        runup_elbow_points.append(p2)
                        # Treat a sustained bowling-arm rise as the start of delivery,
                        # ending the run-up trail rather than using speed to move the marker.
                        if pts[wrist][1] < pts[shoulder][1] - 8:
                            above_shoulder_frames += 1
                        else:
                            above_shoulder_frames = 0
                        if above_shoulder_frames >= 3:
                            runup_complete = True
                            runup_elbow_points.clear()

            # Preserve a blue/purple dotted trace of the elbow throughout the run-up.
            if not runup_complete:
                dot_radius = max(2, round(height * 0.007))
                for dot_i, dot_xy in enumerate(runup_elbow_points):
                    color = (220, 135 + (dot_i % 2) * 30, 70 + (dot_i % 2) * 25)
                    cv2.circle(frame, dot_xy, dot_radius, color, -1, cv2.LINE_AA)

            if bowler_center is not None and person_height > 1:
                center_history.append((bowler_center[0], bowler_center[1], person_height))
                if len(center_history) >= 2:
                    first, last = center_history[0], center_history[-1]
                    elapsed = (len(center_history) - 1) / fps
                    if elapsed > 0:
                        # 1.8 m is an assumed height scale; this is a rough image estimate.
                        px_per_second = math.hypot(last[0] - first[0], last[1] - first[1]) / elapsed
                        mean_height = float(np.mean([item[2] for item in center_history]))
                        speed_kmh = px_per_second * 1.8 / mean_height * 3.6
                        if not math.isfinite(peak_speed_kmh) or speed_kmh > peak_speed_kmh:
                            peak_speed_kmh = speed_kmh
            else:
                center_history.clear()

            draw_speed_gauge(frame, peak_speed_kmh)
            cv2.putText(frame, "*rough 2-D estimate; scale depends on view",
                        (12, height - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.35, min(0.95, width / 1000) * 0.48),
                        (230, 235, 240), 1, cv2.LINE_AA)
            writer.write(frame)
            index += 1
            if index % 60 == 0 or (total and index == total):
                print(f"Processed {index}/{total or '?'} frames", flush=True)
    finally:
        cap.release()
        writer.release()
    print(f"Saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

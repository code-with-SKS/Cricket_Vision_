"""
FULLY AUTOMATIC boundary-catch analysis.

  Input : a video.  Output: annotated clip with fielder/ball markers and a
          one-second SIX/FOUR pause when detections support a decision.
You give NOTHING else - no polygon, no frame, no coordinates.

It runs three detectors:
  1. fielder  (models/yolov8n.pt, person)
  2. ball     (models/cricket_ball_yolov8.pt)
  3. boundary (a trained model - see below)

Boundary backends (pick ONE):
  --roboflow-key KEY   use a hosted Roboflow model (default id boundary-cricket/3)
                       which has a 'boundary line' class.  Free API key at roboflow.com
  --boundary-model P   use a local .pt you trained yourself (see training/README.md)

Usage:
    python scripts/analyse_catch_fullauto.py videos/catch.mp4 --roboflow-key YOUR_KEY
    python scripts/analyse_catch_fullauto.py videos/catch.mp4 --boundary-model models/boundary_yolov8.pt
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cricket_vision import video_io
from cricket_vision.boundary_detect import RoboflowBoundary, LocalBoundary, signed_side

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ball_near_fielder(person_box, ball_box):
    """Return whether the detected ball lies near the fielder's upper body."""
    if person_box is None or ball_box is None:
        return False
    x1, y1, x2, y2 = person_box
    bx = (ball_box[0] + ball_box[2]) / 2
    by = (ball_box[1] + ball_box[3]) / 2
    width = x2 - x1
    height = y2 - y1
    return (x1 - width * 0.10 <= bx <= x2 + width * 0.10 and
            y1 - height * 0.10 <= by <= y1 + height * 0.65)


def ball_grounded_near_fielder(person_box, ball_box, frame_height):
    """Repeated image-space cue for ball-at-ground near a fielder's feet."""
    if person_box is None or ball_box is None:
        return False
    x1, y1, x2, y2 = person_box
    bx = (ball_box[0] + ball_box[2]) / 2
    by = (ball_box[1] + ball_box[3]) / 2
    width, height = x2 - x1, y2 - y1
    upper_body = (x1 - width * 0.60 <= bx <= x2 + width * 0.60 and
                  y1 - height * 0.60 <= by <= y1 + height * 0.15)
    return abs(by - y2) <= max(10, frame_height * 0.035) and not upper_body


def rope_touches_fielder(contour, person_box, frame_shape):
    """Use the curved segmentation contour for rope contact when available."""
    if contour is None or person_box is None:
        return False
    points = np.asarray(contour).reshape(-1, 2)
    height, width = frame_shape[:2]
    pad = max(3, round(min(width, height) * 0.006))
    x1, y1, x2, y2 = person_box
    return bool(((points[:, 0] >= x1 - pad) & (points[:, 0] <= x2 + pad) &
                 (points[:, 1] >= y1 - pad) & (points[:, 1] <= y2 + pad)).any())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--roboflow-key", default=os.environ.get("ROBOFLOW_API_KEY", ""))
    ap.add_argument("--roboflow-model", default="boundary-cricket/3")
    ap.add_argument("--boundary-model", default="")
    ap.add_argument("--hold", type=int, default=0, help="freeze decision frame for this many frames (default: 1 second)")
    ap.add_argument("--stride", type=int, default=2, help="run local detectors every Nth frame")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10**9)
    ap.add_argument("--ball-model", default=os.path.join(ROOT, "models", "cricket_ball_yolov8.pt"))
    ap.add_argument("--person-model", default=os.path.join(ROOT, "models", "yolov8n.pt"))
    args = ap.parse_args()

    if args.start < 0 or args.end < args.start:
        ap.error("--start must be non-negative and --end must be >= --start")
    if args.hold < 0:
        ap.error("--hold must be non-negative")
    if args.stride < 1:
        ap.error("--stride must be at least 1")

    # boundary backend
    if args.boundary_model:
        boundary = LocalBoundary(args.boundary_model, class_names=["boundary"])
    elif args.roboflow_key:
        boundary = RoboflowBoundary(args.roboflow_key, model_id=args.roboflow_model)
    else:
        print("Give a boundary detector:  --roboflow-key KEY  or  --boundary-model path.pt")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("Needs ultralytics:  pip install ultralytics")
        sys.exit(1)
    pm = YOLO(args.person_model)
    bm = YOLO(args.ball_model)

    meta = video_io.read_meta(args.video)
    outdir = os.path.join(ROOT, "output")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.video))[0]
    tmp = os.path.join(outdir, f"{base}_fullauto_raw.mp4")
    final = os.path.join(outdir, f"{base}_fullauto.mp4")

    # --- pass 1: detect everything, decide field side, find crossing ---
    recs = {}
    sides = []
    i = 0
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if args.start <= i <= args.end and (i - args.start) % args.stride == 0:
            rp = pm.predict(f, conf=0.35, classes=[0], imgsz=640, verbose=False)[0]
            box = None
            for b in rp.boxes:
                xy = b.xyxy[0].tolist()
                if box is None or (xy[3] - xy[1]) > (box[3] - box[1]):
                    box = xy
            rb = bm.predict(f, conf=0.1, imgsz=640, verbose=False)[0]
            ball = None
            for b in rb.boxes:
                c = float(b.conf[0])
                if ball is None or c > ball[0]:
                    ball = (c, b.xyxy[0].tolist())
            line = None
            try:
                line = boundary.line(f)
            except Exception as e:
                print("boundary error:", e)

            ball_box = ball[1] if ball else None
            contour = getattr(boundary, "last_contour", None)
            rec = {"box": box, "ball": ball_box, "line": line,
                   "boundary_contour": contour.copy() if contour is not None else None,
                   "ball_with_fielder": ball_near_fielder(box, ball_box),
                   "ball_grounded": ball_grounded_near_fielder(box, ball_box, f.shape[0]),
                   "rope_touch": rope_touches_fielder(contour, box, f.shape)}
            if box is not None and line is not None:
                fx, fy = (box[0] + box[2]) / 2, box[3]
                s = signed_side(line, (fx, fy))
                rec["side"] = s
                sides.append(s)
            recs[i] = rec
        i += 1
    cap.release()

    # Infer the field side from the early valid observations, then require two
    # consecutive sampled observations beyond the rope to avoid one-frame noise.
    crossing_frame = None
    valid_sides = [r["side"] for r in recs.values() if r.get("side") is not None]
    six_frame = None
    four_frame = None
    ordered_frames = sorted(recs)
    if any(recs[n]["boundary_contour"] is not None for n in ordered_frames):
        for a, b in zip(ordered_frames, ordered_frames[1:]):
            if recs[a]["rope_touch"] and recs[b]["rope_touch"]:
                crossing_frame = a
                break
    if valid_sides:
        early = valid_sides[:max(3, len(valid_sides) // 5)]
        field_sign = 1 if np.median(early) >= 0 else -1
        opposite_start = None
        opposite_count = 0
        for frame_no in ([] if crossing_frame is not None else ordered_frames):
            side = recs[frame_no].get("side")
            if side is None:
                continue
            sign = 1 if side >= 0 else -1
            if sign == field_sign:
                opposite_start = None
                opposite_count = 0
            else:
                if opposite_start is None:
                    opposite_start = frame_no
                opposite_count += 1
                if opposite_count >= 2:
                    crossing_frame = opposite_start
                    break

    # Approximate possession by checking whether the ball detection overlaps
    # the fielder's upper body at the crossing or in either preceding sample.
    # This is a visual estimate, not proof of hand contact.
    if crossing_frame is not None:
        prior_samples = [n for n in sorted(recs) if n <= crossing_frame][-3:]
        grounded = [n for n in sorted(recs) if n <= crossing_frame and recs[n]["ball_grounded"]]
        repeated_ground = any(b - a <= args.stride * 3 for a, b in zip(grounded, grounded[1:]))
        if repeated_ground:
            # The ball having touched ground is not a four until it reaches
            # the boundary; freeze on the boundary crossing itself.
            four_frame = crossing_frame
        elif any(recs[n]["ball_with_fielder"] for n in prior_samples):
            six_frame = crossing_frame
        verdict = "SIX candidate" if six_frame is not None else "FOUR candidate" if four_frame is not None else "review required"
        print(f"Detected {verdict} at frame {crossing_frame}")
    else:
        print("No sustained fielder-boundary crossing detected; rendering annotated clip.")

    # --- pass 2: render ---
    writer = video_io.make_writer(tmp, meta)
    cap = cv2.VideoCapture(args.video)
    j = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        d = recs.get(j)
        if d:
            # Keep person and ball detections visible for review, but do not
            # draw the boundary mask/line on the output frames.
            if d["box"] is not None:
                x1, y1, x2, y2 = [int(v) for v in d["box"]]
                cv2.rectangle(f, (x1, y1), (x2, y2), (60, 220, 60), 3)
                cv2.putText(f, "FIELDER", (x1, max(24, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 220, 60), 2)
            if d["ball"] is not None:
                bx1, by1, bx2, by2 = [int(v) for v in d["ball"]]
                cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
                cv2.circle(f, (cx, cy), 18, (0, 0, 255), 3)
                cv2.putText(f, "BALL", (cx + 22, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if j == six_frame and d and d["box"] is not None:
            cv2.rectangle(f, (16, 16), (250, 92), (0, 0, 170), -1)
            cv2.putText(f, "SIX!", (36, 72), cv2.FONT_HERSHEY_DUPLEX, 1.8, (255, 255, 255), 4)
            hold_frames = args.hold or max(1, round(meta.fps))
            for _ in range(hold_frames):
                writer.write(f)
        elif j == four_frame and d:
            cv2.rectangle(f, (16, 16), (250, 92), (0, 110, 220), -1)
            cv2.putText(f, "FOUR", (36, 72), cv2.FONT_HERSHEY_DUPLEX, 1.8, (255, 255, 255), 4)
            hold_frames = args.hold or max(1, round(meta.fps))
            for _ in range(hold_frames):
                writer.write(f)
        elif j == crossing_frame and d and d["box"] is not None:
            cv2.rectangle(f, (16, 16), (610, 82), (0, 110, 220), -1)
            cv2.putText(f, "CROSSING - BALL NOT CONFIRMED", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.write(f)
        else:
            writer.write(f)
        j += 1
    cap.release()
    writer.release()

    try:
        import imageio_ffmpeg, subprocess
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", final], check=True)
        os.remove(tmp)
    except Exception:
        os.replace(tmp, final)
    print(f"Output: {final}")


if __name__ == "__main__":
    main()

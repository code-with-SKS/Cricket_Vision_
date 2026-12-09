"""
AUTOMATIC boundary-catch analysis.

You mark the field polygon ONCE (the area inside the boundary rope). The script
then tracks the fielder and ball, compensates for camera pan, and flags the
first detected frame where the fielder is outside the marked field. This is a
possible boundary event for review; it does not establish ball possession or
prove that the delivery is a six.

Usage:
    # 1. mark the field polygon on frame 0, as x,y pairs separated by ';'
    #    (inside = in play). Then:
    python scripts/analyse_catch_auto.py videos/catch.mp4 \
        --polygon "0,600;300,620;360,1280;0,1280"

    # optional
    python scripts/analyse_catch_auto.py videos/catch.mp4 --polygon "..." \
        --polygon-frame 0 --hold 45 --start 120 --end 260

How to get the polygon: open the video's first frame, note the boundary rope,
and give points that trace the FIELD side of it (3-5 points is enough).

Requires: ultralytics + the two models in models/ (see models/README.md).
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cricket_vision import video_io

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_polygon(s):
    pts = []
    for pair in s.split(";"):
        x, y = pair.split(",")
        pts.append((float(x), float(y)))
    return np.array(pts, dtype=np.float32)


def foot_of(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, y2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--polygon", required=True, help="field region 'x,y;x,y;...'")
    ap.add_argument("--polygon-frame", type=int, default=0,
                    help="frame the polygon was marked on (default 0)")
    ap.add_argument("--hold", type=int, default=45, help="freeze on the possible crossing frame")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10**9)
    ap.add_argument("--ball-model", default=os.path.join(ROOT, "models", "cricket_ball_yolov8.pt"))
    ap.add_argument("--person-model", default=os.path.join(ROOT, "models", "yolov8n.pt"))
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("Needs ultralytics:  pip install ultralytics")
        sys.exit(1)
    for p in (args.ball_model, args.person_model):
        if not os.path.exists(p):
            print(f"Model not found: {p}  (see models/README.md)")
            sys.exit(1)

    pm = YOLO(args.person_model)
    bm = YOLO(args.ball_model)
    poly0 = parse_polygon(args.polygon)

    meta = video_io.read_meta(args.video)
    outdir = os.path.join(ROOT, "output")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.video))[0]
    tmp = os.path.join(outdir, f"{base}_auto_raw.mp4")
    final = os.path.join(outdir, f"{base}_auto.mp4")

    # --- pass 1: track fielder/ball and find a possible field-boundary crossing ---
    cap = cv2.VideoCapture(args.video)
    ref_gray = None
    cum = np.array([0.0, 0.0])
    prev_gray = None
    crossing_frame = None
    recs = {}
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        small = cv2.resize(f, (360, 640))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev_gray is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev_gray, gray)
            cum += np.array([dx, dy]) * (meta.width / 360.0)
        prev_gray = gray

        if args.start <= i <= args.end:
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
            recs[i] = {"box": box, "ball": ball[1] if ball else None}

            if box is not None:
                # polygon shifted by the accumulated camera pan
                poly = (poly0 + cum).astype(np.float32)
                fx, fy = foot_of(box)
                inside = cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(fx), float(fy)), False) >= 0
                if not inside and crossing_frame is None:
                    crossing_frame = i
        i += 1
    cap.release()

    if crossing_frame is None:
        print("Could not detect a fielder leaving the marked field - check the --polygon covers the field.")
        sys.exit(1)
    print(f"Possible fielder boundary crossing at frame: {crossing_frame}")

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
            box, ball = d["box"], d["ball"]
            if box is not None:
                x1, y1, x2, y2 = [int(v) for v in box]
                cv2.rectangle(f, (x1, y1), (x2, y2), (60, 220, 60), 3)
                cv2.putText(f, "FIELDER", (x1, max(24, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 220, 60), 2)
            if ball is not None:
                bx1, by1, bx2, by2 = [int(v) for v in ball]
                cx, cy = (bx1+bx2)//2, (by1+by2)//2
                cv2.circle(f, (cx, cy), 18, (0, 0, 255), 3)
                cv2.putText(f, "BALL", (cx+22, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if j == crossing_frame and d and d["box"] is not None:
            x1, y1, x2, y2 = [int(v) for v in d["box"]]
            fx, fy = (x1+x2)//2, y2
            cv2.rectangle(f, (0, 0), (f.shape[1], 62), (0, 0, 170), -1)
            cv2.putText(f, f"POSSIBLE FIELDER CROSSING (frame {crossing_frame})",
                        (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.circle(f, (fx, fy), 34, (0, 0, 255), 6)
            h = f.shape[0]
            cv2.rectangle(f, (0, h-96), (f.shape[1], h), (0, 0, 200), -1)
            cv2.putText(f, "REVIEW REQUIRED", (24, h-30), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 4)
            for _ in range(args.hold):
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

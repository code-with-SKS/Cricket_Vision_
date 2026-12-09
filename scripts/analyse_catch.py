"""
Reproduce the boundary-CATCH analysis: track the FIELDER (person) and the BALL
(trained model), and drop a SIX indicator at the frame the ball is in hand and
the fielder is on the rope.

This is the script that produced the earlier catch clip - it uses the TRAINED
models, not the colour detector, so it needs `ultralytics` + the two .pt files
in models/ (see models/README.md).

Usage:
    python scripts/analyse_catch.py videos/catch.mp4 --six-frame 181
    python scripts/analyse_catch.py videos/catch.mp4 --six-frame 181 --hold 45

Options:
    --six-frame N   frame number where the SIX indicator should appear
    --hold N        how many extra frames to freeze on it (default 45 = 1.5s)
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cricket_vision import video_io

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--six-frame", type=int, required=True,
                    help="frame where ball is in hand AND fielder on the rope")
    ap.add_argument("--hold", type=int, default=45, help="freeze length in frames")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10**9)
    ap.add_argument("--ball-model", default=os.path.join(ROOT, "models", "cricket_ball_yolov8.pt"))
    ap.add_argument("--person-model", default=os.path.join(ROOT, "models", "yolov8n.pt"))
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("This script needs ultralytics:  pip install ultralytics")
        print("and the models in models/ (see models/README.md).")
        sys.exit(1)

    for p in (args.ball_model, args.person_model):
        if not os.path.exists(p):
            print(f"Model not found: {p}\nSee models/README.md for download links.")
            sys.exit(1)

    bm = YOLO(args.ball_model)
    pm = YOLO(args.person_model)

    meta = video_io.read_meta(args.video)
    outdir = os.path.join(ROOT, "output")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.video))[0]
    tmp = os.path.join(outdir, f"{base}_catch_raw.mp4")
    final = os.path.join(outdir, f"{base}_catch.mp4")

    writer = video_io.make_writer(tmp, meta)
    for i, f in video_io.iter_frames(args.video):
        if i < args.start or i > args.end:
            writer.write(f); continue
        # fielder = tallest person
        rp = pm.predict(f, conf=0.35, classes=[0], imgsz=640, verbose=False)[0]
        box = None
        for b in rp.boxes:
            xy = b.xyxy[0].tolist()
            if box is None or (xy[3] - xy[1]) > (box[3] - box[1]):
                box = xy
        # ball
        rb = bm.predict(f, conf=0.1, imgsz=640, verbose=False)[0]
        ball = None
        for b in rb.boxes:
            c = float(b.conf[0])
            if ball is None or c > ball[0]:
                ball = (c, b.xyxy[0].tolist())

        if box is not None:
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(f, (x1, y1), (x2, y2), (60, 220, 60), 3)
            cv2.putText(f, "FIELDER", (x1, max(24, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 220, 60), 2)
        if ball is not None:
            bx1, by1, bx2, by2 = [int(v) for v in ball[1]]
            cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
            cv2.circle(f, (cx, cy), 18, (0, 0, 255), 3)
            cv2.putText(f, "BALL", (cx + 22, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if i == args.six_frame:
            cv2.rectangle(f, (0, 0), (f.shape[1], 62), (0, 0, 170), -1)
            cv2.putText(f, "Ball in hand + foot on rope  ->  SIX", (14, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)
            if box is not None:
                fx, fy = (x1 + x2) // 2, y2
                cv2.circle(f, (fx, fy), 34, (0, 0, 255), 6)
                cv2.circle(f, (fx, fy), 46, (0, 0, 255), 3)
            h = f.shape[0]
            cv2.rectangle(f, (0, h - 96), (f.shape[1], h), (0, 0, 200), -1)
            cv2.putText(f, "SIX", (24, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.9, (255, 255, 255), 5)
            for _ in range(args.hold):
                writer.write(f)
        else:
            writer.write(f)
    writer.release()

    # re-encode to H.264 if ffmpeg is available
    try:
        import imageio_ffmpeg, subprocess
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", final], check=True)
        os.remove(tmp)
        print(f"Output: {final}")
    except Exception:
        os.replace(tmp, final)
        print(f"Output: {final}  (install imageio-ffmpeg to get H.264)")


if __name__ == "__main__":
    main()

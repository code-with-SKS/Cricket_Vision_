"""
Track a ball (RED or WHITE) in a range of frames of YOUR video and write an
annotated clip. Useful for the boundary phase of a delivery.

Usage:
    python scripts/track_ball.py path/to/video.mp4 --start 300 --end 449
    python scripts/track_ball.py path/to/video.mp4 --kind white

Options:
    --kind auto|red|white   which colour path to use (default auto = both)
    --scale 0.5             process at this scale (smaller = faster)
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cricket_vision.ball_detection import detect_balls, pick_nearest
from cricket_vision import video_io

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10**9)
    ap.add_argument("--kind", default="auto", choices=["auto", "red", "white"])
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()

    kinds = ("red", "white") if args.kind == "auto" else (args.kind,)
    meta = video_io.read_meta(args.video)
    outdir = os.path.join(ROOT, "output")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.video))[0]
    outpath = os.path.join(outdir, f"{base}_tracked.mp4")

    writer = video_io.make_writer(outpath, meta)
    pos = None
    vel = (0.0, 0.0)
    trail = []
    for i, frame in video_io.iter_frames(args.video):
        if i < args.start or i > args.end:
            writer.write(frame)
            continue
        small = cv2.resize(frame, (int(meta.width * args.scale), int(meta.height * args.scale)))
        cands = detect_balls(small, kinds=kinds)
        pred = (pos[0] + vel[0], pos[1] + vel[1]) if pos else None
        pick = pick_nearest(cands, pred, gate=70)
        if pick is not None:
            x, y = pick.x / args.scale, pick.y / args.scale
            if pos:
                vel = (0.6 * vel[0] + 0.4 * (x - pos[0]), 0.6 * vel[1] + 0.4 * (y - pos[1]))
            pos = (x, y)
        elif pos:
            pos = (pos[0] + vel[0], pos[1] + vel[1])
        if pos:
            trail.append((int(pos[0]), int(pos[1])))
        for a, b in zip(trail[-30:-1], trail[-29:]):
            cv2.line(frame, a, b, (0, 255, 255), 3)
        if pos:
            cv2.circle(frame, (int(pos[0]), int(pos[1])), 20, (0, 0, 255), 3)
        writer.write(frame)
    writer.release()
    print(f"Annotated clip: {outpath}")


if __name__ == "__main__":
    main()

"""
Run the ball & boundary analysis on YOUR video.

Usage:
    python scripts/run_on_video.py path/to/video.mp4
    python scripts/run_on_video.py path/to/video.mp4 --polygon "0,320;960,180;960,540;0,540"

--polygon is the FIELD region (inside = in play), given as x,y pairs separated
by ';'. If you omit it, a default full-frame polygon is used and you should
adjust it to match your clip (mark the boundary rope on the first frame).

Output: output/<name>_annotated.mp4  and  output/<name>_critical.png
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cricket_vision.config import PipelineConfig, BoundaryConfig
from cricket_vision.pipeline import run_boundary_analysis
from cricket_vision import video_io

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_polygon(s, w, h):
    if not s:
        return [(0, int(h * 0.6)), (w, int(h * 0.35)), (w, h), (0, h)]
    pts = []
    for pair in s.split(";"):
        x, y = pair.split(",")
        pts.append((float(x), float(y)))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="path to your video file")
    ap.add_argument("--polygon", default="", help="field polygon 'x1,y1;x2,y2;...'")
    ap.add_argument("--detector", default="classical", choices=["classical", "yolo"],
                    help="'classical' = colour ball detector, 'yolo' = trained model")
    ap.add_argument("--model", default="", help="path to a YOLO ball model (for --detector yolo)")
    args = ap.parse_args()

    meta = video_io.read_meta(args.video)
    poly = parse_polygon(args.polygon, meta.width, meta.height)

    cfg = PipelineConfig()
    cfg.boundary = BoundaryConfig(polygon=poly, near_threshold_px=25)
    cfg.detection.mode = args.detector
    if args.model:
        cfg.detection.model_path = args.model

    outdir = os.path.join(ROOT, "output")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.video))[0]
    annotated = os.path.join(outdir, f"{base}_annotated.mp4")

    out = run_boundary_analysis(args.video, annotated, cfg, boundary_polygon=poly)
    r = out.result
    print("=" * 52)
    print(f"video            : {args.video}")
    print(f"frames processed : {out.processed_frames}")
    print(f"frames tracked   : {out.tracked_frames}")
    print(f"verdict          : {r.verdict}")
    print(f"critical frame   : {r.critical_frame}")
    print(f"contact point    : {r.contact_point}")
    print("=" * 52)
    if out.critical_frame_image is not None:
        cv2.imwrite(os.path.join(outdir, f"{base}_critical.png"), out.critical_frame_image)
    print(f"Annotated video  : {annotated}")


if __name__ == "__main__":
    main()

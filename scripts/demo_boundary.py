"""
Demo 1 - synthetic ball & boundary analysis (no video needed).

Renders a synthetic cricket clip, runs the ball/boundary pipeline on it, and
writes an annotated video, the critical-frame still, and a filmstrip.

Run:  python scripts/demo_boundary.py
"""
import os
import sys
import shutil

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cricket_vision.config import PipelineConfig, BoundaryConfig
from cricket_vision.demo_clip import make_demo_clip, traj_outside, BOUNDARY_POLYGON
from cricket_vision.pipeline import run_boundary_analysis
from cricket_vision import video_io

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")


def main():
    os.makedirs(OUT, exist_ok=True)
    clip = make_demo_clip(os.path.join(OUT, "demo_clip.mp4"), trajectory=traj_outside)

    cfg = PipelineConfig()
    cfg.boundary = BoundaryConfig(polygon=BOUNDARY_POLYGON, near_threshold_px=25)

    annotated = os.path.join(OUT, "demo_annotated.mp4")
    out = run_boundary_analysis(clip, annotated, cfg, boundary_polygon=BOUNDARY_POLYGON)
    r = out.result

    print("=" * 52)
    print("Boundary analysis (synthetic demo)")
    print("=" * 52)
    print(f"frames processed : {out.processed_frames}")
    print(f"frames tracked   : {out.tracked_frames}")
    print(f"verdict          : {r.verdict}")
    print(f"critical frame   : {r.critical_frame}")
    print(f"contact point    : {r.contact_point}")
    print("=" * 52)

    if out.critical_frame_image is not None:
        cv2.imwrite(os.path.join(OUT, "critical_frame.png"), out.critical_frame_image)
    print(f"Outputs written to: {OUT}")


if __name__ == "__main__":
    main()

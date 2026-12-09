"""
Pipeline orchestrator: ties detection -> tracking -> boundary -> overlays.

``run_boundary_analysis`` streams a clip once, tracks the ball, and writes an
annotated video plus returns a :class:`BoundaryResult`. It also keeps the
critical frame so the caller can export a still image.
"""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .boundary import BoundaryRegion, BoundaryResult
from .config import PipelineConfig
from .detection import BallDetector
from .tracking import BallTracker
from . import video_io, visualization as viz


@dataclass
class PipelineOutput:
    result: BoundaryResult
    annotated_path: str
    critical_frame_image: Optional[np.ndarray]
    processed_frames: int
    tracked_frames: int


def run_boundary_analysis(
    video_path: str,
    output_path: str,
    cfg: PipelineConfig,
    boundary_polygon=None,
) -> PipelineOutput:
    polygon = boundary_polygon or cfg.boundary.polygon
    if polygon is None:
        raise ValueError("No boundary polygon supplied (pass boundary_polygon=...)")

    meta = video_io.read_meta(video_path)
    region = BoundaryRegion(polygon)
    detector = BallDetector(cfg.detection)
    tracker = BallTracker(cfg.tracking)
    writer = video_io.make_writer(output_path, meta, cfg.output_fps)

    critical_frame_image = None
    processed = 0

    # Pass 1: stream once, track, and record everything needed for the verdict.
    for idx, frame in video_io.iter_frames(video_path):
        processed += 1
        detections = detector.detect(frame)
        point = tracker.step(detections, idx)

        viz.draw_boundary(frame, region)
        viz.draw_trail(frame, tracker.history, cfg.trail_length)
        if point is not None:
            viz.draw_ball(frame, point, radius=8)
        viz.draw_panel(frame, ["Cricket Vision", f"frame {idx}"])
        writer.write(frame)

    writer.release()

    result = region.analyse(tracker.history)

    # Pass 2: re-write the annotated video with the final overlay on the
    # critical frame (we know the verdict only after the full pass).
    if result.critical_frame is not None:
        _annotate_critical(video_path, output_path, region, tracker, cfg, result, meta)

    # Extract the critical-frame still for the report / deliverables.
    if result.critical_frame is not None:
        for idx, frame in video_io.iter_frames(video_path):
            if idx == result.critical_frame:
                viz.draw_boundary(frame, region)
                viz.draw_trail(frame, tracker.history, cfg.trail_length)
                viz.draw_critical_marker(frame, result.contact_point, result.verdict)
                viz.draw_panel(frame, [
                    "Cricket Vision - critical frame",
                    f"frame {idx}",
                    f"verdict: {result.verdict}",
                ])
                critical_frame_image = frame
                break

    return PipelineOutput(
        result=result,
        annotated_path=output_path,
        critical_frame_image=critical_frame_image,
        processed_frames=processed,
        tracked_frames=len(tracker.history),
    )


def _annotate_critical(video_path, output_path, region, tracker, cfg, result, meta):
    """Second pass: overlay the contact marker + verdict on the critical frame."""
    tmp = output_path + ".tmp.mp4"
    writer = video_io.make_writer(tmp, meta, cfg.output_fps)
    for idx, frame in video_io.iter_frames(video_path):
        viz.draw_boundary(frame, region)
        viz.draw_trail(frame, tracker.history, cfg.trail_length)
        if idx == result.critical_frame:
            viz.draw_critical_marker(frame, result.contact_point, result.verdict)
            # freeze the frame a little by writing it a few times
            for _ in range(8):
                writer.write(frame.copy())
        else:
            viz.draw_panel(frame, ["Cricket Vision", f"frame {idx}"])
            writer.write(frame)
    writer.release()
    import os
    os.replace(tmp, output_path)

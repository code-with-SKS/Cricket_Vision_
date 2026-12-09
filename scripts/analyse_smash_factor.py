"""Render a video-only Smash Factor style batting overlay.

This is a visual prototype, not a replacement for bat-mounted sensors. It
tracks a seeded bat feature in 2-D pixels and intentionally marks sensor-only
metrics as unavailable instead of inventing calibrated cricket measurements.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np


def read_segment(path: Path, start: float, end: float, tracking_scale: float):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open input video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first, last = max(0, int(round(start * fps))), min(total, int(round(end * fps)))
    if last - first < 3:
        cap.release()
        raise SystemExit("The selected time range has fewer than three frames.")
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    original_size = None
    grays: list[np.ndarray] = []
    for _ in range(first, last):
        ok, frame = cap.read()
        if not ok:
            break
        if original_size is None:
            original_size = (frame.shape[1], frame.shape[0])
        tracking = cv2.resize(frame, None, fx=tracking_scale, fy=tracking_scale,
                              interpolation=cv2.INTER_AREA)
        grays.append(cv2.cvtColor(tracking, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not grays:
        raise SystemExit("No frames could be read from the selected range.")
    return fps, first, grays, original_size


def track_seeded_bat(grays: list[np.ndarray], seed_index: int,
                     seed_points: np.ndarray) -> list[np.ndarray | None]:
    """Track three features on the bat in both directions from the seed frame."""
    tracks: list[np.ndarray | None] = [None] * len(grays)
    tracks[seed_index] = seed_points.astype(np.float32).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01)
    for direction in (-1, 1):
        index = seed_index
        points = tracks[seed_index].copy()
        alive = np.ones((len(points),), dtype=bool)
        while 0 <= index + direction < len(grays):
            nxt = index + direction
            moved, status, _ = cv2.calcOpticalFlowPyrLK(
                grays[index], grays[nxt], points, None,
                winSize=(25, 25), maxLevel=3, criteria=criteria,
            )
            if moved is None or status is None:
                break
            returned, back_status, _ = cv2.calcOpticalFlowPyrLK(
                grays[nxt], grays[index], moved, None,
                winSize=(25, 25), maxLevel=3, criteria=criteria,
            )
            if returned is None or back_status is None:
                break
            fb_error = np.linalg.norm(returned.reshape(-1, 2) -
                                      points.reshape(-1, 2), axis=1)
            step_size = np.linalg.norm(moved.reshape(-1, 2) -
                                      points.reshape(-1, 2), axis=1)
            # Reject optical-flow jumps and points that do not return close to
            # their origin. It is better to show an untracked gap than a false
            # bat path on fast, blurred swing frames.
            valid = (status.reshape(-1).astype(bool) &
                     back_status.reshape(-1).astype(bool) &
                     (fb_error <= 3.0) & (step_size <= 50.0))
            alive &= valid
            moved[~alive] = points[~alive]
            tracks[nxt] = moved.copy() if alive.sum() >= 2 else None
            points = moved
            index = nxt
    return tracks


def draw_panel(frame: np.ndarray, speed: float, peak: float, source_fps: float,
               playback_fps: float) -> None:
    h, w = frame.shape[:2]
    panel_w = min(344, w - 28)
    panel_h = min(320, h - 32)
    x, y = 14, 14
    layer = frame.copy()
    cv2.rectangle(layer, (x, y), (x + panel_w, y + panel_h), (12, 20, 31), -1)
    cv2.addWeighted(layer, 0.88, frame, 0.12, 0, dst=frame)
    cv2.rectangle(frame, (x, y), (x + panel_w, y + panel_h), (58, 83, 103), 2,
                  cv2.LINE_AA)
    cv2.putText(frame, "SMASH FACTOR", (x + 17, y + 34),
                cv2.FONT_HERSHEY_DUPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "VIDEO-BASED ESTIMATES", (x + 18, y + 59),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (135, 205, 245), 1, cv2.LINE_AA)

    rows = [
        ("BAT TIP SPEED (2-D)", f"{speed:.0f} px/s" if math.isfinite(speed) else "TRACKING"),
        ("LAUNCH ANGLE", "N/A  -  3-D calibration needed"),
        ("QUALITY", "N/A  -  bat vibration sensor needed"),
        ("POWER", "N/A  -  calibrated impact data needed"),
        ("IMPACT LOCATION", "N/A  -  contact not confirmed"),
    ]
    row_y = y + 81
    row_h = 32
    for i, (label, value) in enumerate(rows):
        yy = row_y + i * row_h
        cv2.line(frame, (x + 15, yy + row_h - 3), (x + panel_w - 15, yy + row_h - 3),
                 (43, 58, 73), 1, cv2.LINE_AA)
        cv2.putText(frame, label, (x + 17, yy + 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.31, (218, 226, 234), 1, cv2.LINE_AA)
        cv2.putText(frame, value, (x + 17, yy + 27), cv2.FONT_HERSHEY_SIMPLEX,
                    0.39, (255, 255, 255) if i == 0 else (171, 185, 199),
                    1, cv2.LINE_AA)
    footer_y = row_y + len(rows) * row_h + 5
    cv2.putText(frame, f"PEAK BAT TIP: {peak:.0f} px/s" if math.isfinite(peak)
                else "PEAK BAT TIP: tracking",
                (x + 17, footer_y), cv2.FONT_HERSHEY_SIMPLEX, 0.39,
                (80, 220, 157), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Source {source_fps:g} fps | slow playback {playback_fps:g} fps",
                (x + 17, min(y + panel_h - 8, footer_y + 22)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.31, (174, 190, 205), 1, cv2.LINE_AA)


def paint_bat_track(frame: np.ndarray, points: np.ndarray | None,
                    history: list[tuple[int, int]]) -> None:
    # The colored sweep is the tracked bat-tip path from this clip, not a fixed
    # decorative fan. It fades to emphasize the latest section of the swing.
    if len(history) >= 2:
        tail = history[-22:]
        for j in range(1, len(tail)):
            fade = j / max(1, len(tail) - 1)
            color = (int(220 * (1 - fade) + 70 * fade),
                     int(70 * (1 - fade) + 230 * fade),
                     int(180 * (1 - fade) + 110 * fade))
            cv2.line(frame, tail[j - 1], tail[j], color, 3, cv2.LINE_AA)
            if j % 3 == 0:
                cv2.circle(frame, tail[j], 4, color, -1, cv2.LINE_AA)
    if points is None:
        return
    # Source ordering is tip, middle, handle. Draw only when all three features
    # exist in the current frame; no artificial pose/markers are synthesized.
    tip, middle, handle = [tuple(np.round(p).astype(int)) for p in points]
    cv2.line(frame, handle, tip, (230, 185, 58), 5, cv2.LINE_AA)
    cv2.circle(frame, handle, 8, (205, 105, 210), -1, cv2.LINE_AA)
    cv2.circle(frame, middle, 7, (80, 210, 245), -1, cv2.LINE_AA)
    cv2.circle(frame, tip, 10, (83, 240, 172), -1, cv2.LINE_AA)
    cv2.circle(frame, tip, 15, (245, 245, 245), 2, cv2.LINE_AA)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", default="videos/gill.mp4")
    parser.add_argument("--start", type=float, default=3.0,
                        help="Segment start in source-video seconds (default: 3)")
    parser.add_argument("--end", type=float, default=9.0,
                        help="Segment end in source-video seconds (default: 9)")
    parser.add_argument("--seed-time", type=float, default=6.0,
                        help="Time of the visible bat seed frame in source seconds")
    parser.add_argument("--slow-factor", type=float, default=2.0)
    parser.add_argument("--output", default="output/gill_smash_factor_slowmo.mp4")
    parser.add_argument("--tip-x", type=float, default=214.0)
    parser.add_argument("--tip-y", type=float, default=340.0)
    parser.add_argument("--middle-x", type=float, default=223.0)
    parser.add_argument("--middle-y", type=float, default=415.0)
    parser.add_argument("--handle-x", type=float, default=231.0)
    parser.add_argument("--handle-y", type=float, default=510.0)
    args = parser.parse_args()
    source, output = Path(args.video).resolve(), Path(args.output).resolve()
    if not source.is_file():
        raise SystemExit(f"Input video not found: {source}")
    if args.start < 0 or args.end <= args.start or args.slow_factor < 1:
        raise SystemExit("Provide a valid segment and a slow factor of at least 1.")
    if not args.start <= args.seed_time < args.end:
        raise SystemExit("--seed-time must fall inside the selected segment.")

    tracking_scale = 0.5
    fps, first, grays, frame_size = read_segment(source, args.start, args.end,
                                                 tracking_scale)
    assert frame_size is not None
    seed = min(len(grays) - 1, max(0, round(args.seed_time * fps) - first))
    raw_seed = np.array([[args.tip_x, args.tip_y], [args.middle_x, args.middle_y],
                         [args.handle_x, args.handle_y]], dtype=np.float32)
    points_small = raw_seed * tracking_scale
    tracks_small = track_seeded_bat(grays, seed, points_small)
    # The tracking frames are half-size; scale the points back to the source.
    tracks = [None if row is None else row.reshape(-1, 2) / tracking_scale
              for row in tracks_small]

    output.parent.mkdir(parents=True, exist_ok=True)
    out_fps = fps / args.slow_factor
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                             out_fps, frame_size)
    if not writer.isOpened():
        writer.release()
        raise SystemExit(f"Could not create output video: {output}")
    cap = cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    history: list[tuple[int, int]] = []
    instantaneous: list[float] = []
    for i, tracked in enumerate(tracks):
        ok, frame = cap.read()
        if not ok:
            break
        speed = math.nan
        if tracked is not None:
            tip = tracked[0]
            history.append(tuple(np.round(tip).astype(int)))
            if i > 0 and tracks[i - 1] is not None:
                speed = float(np.linalg.norm(tip - tracks[i - 1][0]) * fps)
                instantaneous.append(speed)
            paint_bat_track(frame, tracked, history)
        peak = max(instantaneous) if instantaneous else math.nan
        draw_panel(frame, speed, peak, fps, out_fps)
        # Keep a small unobtrusive source-time readout to make review repeatable.
        timestamp = (first + i) / fps
        cv2.putText(frame, f"SOURCE {timestamp:05.2f}s", (frame.shape[1] - 182, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
        writer.write(frame)
    cap.release()
    writer.release()
    peak = max(instantaneous) if instantaneous else math.nan
    print(f"Saved Smash Factor style demo: {output}")
    print(f"Source segment: {first/fps:.2f}-{(first+len(tracks))/fps:.2f}s; "
          f"source FPS {fps:g}; playback FPS {out_fps:g} ({args.slow_factor:g}x slow).")
    print(f"Peak tracked bat-tip image speed: {peak:.1f} px/s (not calibrated to km/h).")
    print("Bat-tip speed is image-plane px/s, not calibrated km/h. Launch angle, "
          "quality, power and impact location are marked N/A because this "
          "video-only setup cannot measure them reliably.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

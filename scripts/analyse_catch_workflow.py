"""
FULLY AUTOMATIC boundary-catch analysis using YOUR Roboflow workflow.

The workflow already detects all three things - cricket ball, boundary rope and
fielder - so this script needs NOTHING from you but the video (and your key).

Usage:
    python scripts/analyse_catch_workflow.py videos/my_clip.mp4 --key YOUR_KEY
    python scripts/analyse_catch_workflow.py videos/my_clip.mp4 --key YOUR_KEY --start 120 --end 260

Default workflow: saransh-kumar-singh-s-workspace/cricket-boundary-decisions
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cricket_vision import video_io
from cricket_vision.roboflow_workflow import RoboflowWorkflow, signed_side

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WF = "saransh-kumar-singh-s-workspace/cricket-boundary-decisions"


def _local_cfg():
    try:
        import config_local
        return (getattr(config_local, "ROBOFLOW_API_KEY", ""),
                getattr(config_local, "ROBOFLOW_WORKFLOW", DEFAULT_WF))
    except Exception:
        return "", DEFAULT_WF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    _ck, _cw = _local_cfg()
    ap.add_argument("--key", default=(os.environ.get("ROBOFLOW_API_KEY") or _ck))
    ap.add_argument("--workflow", default=DEFAULT_WF, help="workspace/workflow-id")
    ap.add_argument("--hold", type=int, default=45)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10**9)
    args = ap.parse_args()

    ws, wf = args.workflow.split("/", 1)
    client = RoboflowWorkflow(args.key, ws, wf)

    meta = video_io.read_meta(args.video)
    outdir = os.path.join(ROOT, "output")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.video))[0]
    tmp = os.path.join(outdir, f"{base}_wf_raw.mp4")
    final = os.path.join(outdir, f"{base}_wf.mp4")

    # pass 1: detect everything, find the crossing frame
    recs = {}
    sides = []
    cap = cv2.VideoCapture(args.video)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if args.start <= i <= args.end:
            try:
                preds = client.predict(f)
            except Exception as e:
                print(f"  frame {i}: API error: {e}")
                preds = []
            fld = RoboflowWorkflow.pick(preds, "fielder")
            ball = RoboflowWorkflow.pick(preds, "ball")
            rope = RoboflowWorkflow.pick(preds, "rope")
            rec = {"fld": fld, "ball": ball, "rope": rope, "side": None}
            if fld is not None and rope is not None:
                line = RoboflowWorkflow.rope_line(rope)
                rec["side"] = signed_side(line, fld.foot)
                sides.append(rec["side"])
            recs[i] = rec
            if i % 20 == 0:
                print(f"  frame {i}: fielder={fld is not None} ball={ball is not None} rope={rope is not None}")
        i += 1
    cap.release()

    if len(sides) < 3:
        print("Too few frames with both fielder and rope detected.")
        sys.exit(1)

    # field side = the side the fielder is on at the start
    early = sides[:max(3, len(sides) // 5)]
    field_sign = 1 if np.median(early) >= 0 else -1
    six_frame = None
    for i in sorted(recs):
        s = recs[i]["side"]
        if s is None:
            continue
        sign = 1 if s >= 0 else -1
        if sign != field_sign:
            six_frame = i
            break
    if six_frame is None:
        print("No boundary crossing detected.")
        sys.exit(1)
    print(f"Auto-detected SIX frame: {six_frame}")

    # pass 2: render
    writer = video_io.make_writer(tmp, meta)
    cap = cv2.VideoCapture(args.video)
    j = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        d = recs.get(j)
        if d:
            if d["rope"] is not None:
                (x1, y1), (x2, y2) = RoboflowWorkflow.rope_line(d["rope"])
                cv2.line(f, (int(x1), int(y1)), (int(x2), int(y2)), (255, 120, 0), 4)
                cv2.putText(f, "BOUNDARY", (int(x1), max(24, int(y1) - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 120, 0), 2)
            if d["fld"] is not None:
                b = d["fld"]
                x1, y1 = int(b.x - b.w / 2), int(b.y - b.h / 2)
                x2, y2 = int(b.x + b.w / 2), int(b.y + b.h / 2)
                cv2.rectangle(f, (x1, y1), (x2, y2), (60, 220, 60), 3)
                cv2.putText(f, "FIELDER", (x1, max(24, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 220, 60), 2)
            if d["ball"] is not None:
                cv2.circle(f, (int(d["ball"].x), int(d["ball"].y)), 18, (0, 0, 255), 3)
                cv2.putText(f, "BALL", (int(d["ball"].x) + 22, int(d["ball"].y)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if j == six_frame and d and d["fld"] is not None:
            fx, fy = int(d["fld"].x), int(d["fld"].y + d["fld"].h / 2)
            cv2.rectangle(f, (0, 0), (f.shape[1], 62), (0, 0, 170), -1)
            cv2.putText(f, f"AUTO (workflow): over the boundary  (frame {six_frame})",
                        (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.circle(f, (fx, fy), 34, (0, 0, 255), 6)
            h = f.shape[0]
            cv2.rectangle(f, (0, h - 96), (f.shape[1], h), (0, 0, 200), -1)
            cv2.putText(f, "SIX", (24, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.9, (255, 255, 255), 5)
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
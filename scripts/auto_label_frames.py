"""
Auto-label frames from a video using YOUR Roboflow workflow, then write a
YOLO-format dataset you can fine-tune on.

The workflow already detects `boundary rope` + `cricket ball`, so we use it as
the labeller - no manual drawing.

Usage:
    python scripts/auto_label_frames.py videos/my_clip_clean.mp4 --start 100 --end 320 --stride 4
    -> writes ./finetune_dataset/{images,labels}/{train,val} + data.yaml

Zip the finetune_dataset folder and upload it to Colab (see finetune_colab.ipynb).
"""
import argparse
import base64
import json
import os
import shutil
import math
import urllib.request

import cv2

ENDPOINT = "https://serverless.roboflow.com/infer/workflows/{ws}/{wf}"
DEFAULT_WF = "saransh-kumar-singh-s-workspace/cricket-boundary-decisions"
CLASSES = ["boundary", "cricket-ball"]


def _local_cfg():
    try:
        import config_local
        return (getattr(config_local, "ROBOFLOW_API_KEY", ""),
                getattr(config_local, "ROBOFLOW_WORKFLOW", DEFAULT_WF))
    except Exception:
        return "", DEFAULT_WF


def call(key, ws, wf, frame):
    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        raise ValueError("Could not encode video frame")
    body = json.dumps({"api_key": key,
                       "inputs": {"image": {"type": "base64",
                                            "value": base64.b64encode(buf).decode()}}}).encode()
    req = urllib.request.Request(ENDPOINT.format(ws=ws, wf=wf), data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        data = json.loads(r.read().decode())
    if not isinstance(data, dict) or not isinstance(data.get("outputs", []), list):
        raise ValueError("Roboflow returned an invalid workflow response")
    out = []
    for o in data.get("outputs", []):
        if not isinstance(o, dict):
            continue
        if o.get("error_status"):
            raise RuntimeError(f"Roboflow workflow error: {o.get('error') or o.get('error_status')}")
        inner = o.get("predictions", {})
        items = inner.get("predictions", []) if isinstance(inner, dict) else []
        for p in items:
            try:
                cls = str(p.get("class", "")).strip().lower()
                x, y = float(p["x"]), float(p["y"])
                bw, bh = float(p["width"]), float(p["height"])
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
            if cls and all(math.isfinite(v) for v in (x, y, bw, bh)) and bw > 0 and bh > 0:
                out.append((cls, x, y, bw, bh))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--key", default=None)
    ap.add_argument("--workflow", default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10 ** 9)
    ap.add_argument("--stride", type=int, default=4, help="label every Nth frame")
    ap.add_argument("--out", default="finetune_dataset")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output dataset")
    args = ap.parse_args()

    if args.start < 0 or args.end < args.start:
        ap.error("--start must be non-negative and --end must be >= --start")
    if args.stride <= 0:
        ap.error("--stride must be greater than zero")
    if not 0 < args.val_frac < 1:
        ap.error("--val-frac must be between 0 and 1")

    ck, cw = _local_cfg()
    key = args.key or os.environ.get("ROBOFLOW_API_KEY") or ck
    wf = args.workflow or cw
    if wf.count("/") != 1 or not all(part.strip() for part in wf.split("/", 1)):
        ap.error("--workflow must be in workspace/workflow-id format")
    ws, wfid = (part.strip() for part in wf.split("/", 1))
    if not key:
        raise SystemExit("No key found - edit config_local.py")
    out_abs = os.path.abspath(args.out)
    if out_abs == os.path.abspath(os.path.dirname(out_abs)) or out_abs == os.path.abspath(os.getcwd()):
        ap.error("--out must name a dedicated dataset directory")
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    if os.path.exists(out_abs):
        if not args.overwrite and os.listdir(out_abs):
            raise SystemExit(f"Output directory is not empty: {out_abs} (pass --overwrite to replace it)")
        if args.overwrite:
            shutil.rmtree(out_abs)
    os.makedirs(out_abs, exist_ok=True)
    args.out = out_abs

    raw_img = os.path.join(args.out, "_images")
    raw_lbl = os.path.join(args.out, "_labels")
    for d in (raw_img, raw_lbl):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)

    i, kept = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.start <= i <= args.end and (i - args.start) % args.stride == 0:
            try:
                preds = call(key, ws, wfid, frame)
            except Exception as e:
                cap.release()
                raise SystemExit(f"Roboflow request failed at frame {i}: {e}") from e
            h, w = frame.shape[:2]
            lines = []
            for cls, x, y, bw, bh in preds:
                if "rope" in cls or "boundary" in cls:
                    cid = 0
                elif "ball" in cls:
                    cid = 1
                else:
                    continue
                # Roboflow returns center/size in pixels. Clip boxes to the image.
                x1, y1 = max(0.0, x - bw / 2), max(0.0, y - bh / 2)
                x2, y2 = min(float(w), x + bw / 2), min(float(h), y + bh / 2)
                if x2 <= x1 or y2 <= y1:
                    continue
                lines.append(f"{cid} {(x1+x2)/(2*w):.6f} {(y1+y2)/(2*h):.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
            if lines:                       # keep only frames with something in them
                name = f"frame_{i:05d}"
                if not cv2.imwrite(os.path.join(raw_img, name + ".jpg"), frame):
                    cap.release()
                    raise OSError(f"Could not save frame {i}")
                with open(os.path.join(raw_lbl, name + ".txt"), "w", encoding="utf-8") as label_file:
                    label_file.write("\n".join(lines) + "\n")
                kept += 1
            if i % 25 == 0:
                print(f"frame {i}: labelled {kept}", flush=True)
        i += 1
    cap.release()

    # Keep adjacent video frames together: a random split leaks near-duplicates
    # across train and validation and makes the reported score misleading.
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(raw_img))
    if len(names) < 2:
        raise SystemExit("Fewer than two frames received usable labels; cannot make train/validation splits")
    n_val = min(len(names) - 1, max(1, int(round(len(names) * args.val_frac))))
    splits = {"train": names[:-n_val], "val": names[-n_val:]}
    for split, items in splits.items():
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(args.out, sub, split), exist_ok=True)
        for nm in items:
            shutil.copy(os.path.join(raw_img, nm + ".jpg"),
                        os.path.join(args.out, "images", split, nm + ".jpg"))
            shutil.copy(os.path.join(raw_lbl, nm + ".txt"),
                        os.path.join(args.out, "labels", split, nm + ".txt"))
    shutil.rmtree(raw_img, ignore_errors=True)
    shutil.rmtree(raw_lbl, ignore_errors=True)

    with open(os.path.join(args.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(args.out)}\n")
        f.write("train: images/train\nval: images/val\n")
        f.write(f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")

    print(f"\nDone. {kept} labelled frames -> {args.out}")
    print(f"  train: {len(splits['train'])}   val: {len(splits['val'])}")
    print(f"  Zip the '{args.out}' folder and upload it to Colab.")


if __name__ == "__main__":
    main()

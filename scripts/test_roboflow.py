"""
Diagnostic: call your Roboflow model/workflow on ONE frame and print the raw
response, so we can wire the pipeline to it exactly.

Run (from the project root):
    python scripts/test_roboflow.py --key YOUR_KEY --image path\\to\\frame.jpg
    python scripts/test_roboflow.py --key YOUR_KEY --video videos/my_clip.mp4 --frame 181

    # if you built a workflow instead of a model:
    python scripts/test_roboflow.py --key YOUR_KEY --workflow saransh-kumar-singh-s-workspace/cricket-boundary-decisions --image frame.jpg

It prints the JSON the API returns. Copy that here.
"""
import argparse
import base64
import json
import os
import sys
import urllib.request

import cv2


def encode_jpg(path=None, video=None, frame=None):
    if path:
        img = cv2.imread(path)
    else:
        cap = cv2.VideoCapture(video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = cap.read()
        cap.release()
        if not ok:
            raise SystemExit("could not read that frame")
    ok, buf = cv2.imencode(".jpg", img)
    return base64.b64encode(buf).decode()


def post(url, data, headers):
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=90) as r:
        return r.status, r.read().decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--model", default="boundary-cricket/3", help="model id, e.g. workspace/project/3")
    ap.add_argument("--workflow", default="", help="workspace/workflow-id (overrides --model)")
    ap.add_argument("--image", default="")
    ap.add_argument("--video", default="")
    ap.add_argument("--frame", type=int, default=0)
    args = ap.parse_args()

    b64 = encode_jpg(args.image or None, args.video or None, args.frame)

    try:
        if args.workflow:
            ws, wf = args.workflow.split("/", 1)
            url = f"https://serverless.roboflow.com/infer/workflows/{ws}/{wf}"
            body = json.dumps({"api_key": args.key,
                               "inputs": {"image": {"type": "base64", "value": b64}}}).encode()
            st, out = post(url, body, {"Content-Type": "application/json"})
        else:
            url = f"https://detect.roboflow.com/{args.model}?api_key={args.key}"
            st, out = post(url, b64.encode(), {"Content-Type": "application/x-www-form-urlencoded"})
    except Exception as e:
        body = getattr(e, "read", lambda: b"")()
        print("HTTP ERROR:", getattr(e, "code", "?"), str(e))
        if body:
            print(body.decode()[:800])
        sys.exit(1)

    print("HTTP", st)
    try:
        print(json.dumps(json.loads(out), indent=2)[:2000])
    except Exception:
        print(out[:2000])


if __name__ == "__main__":
    main()

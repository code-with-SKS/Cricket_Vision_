"""
Debug: run your boundary model on a few frames and print what it detects.

Usage:
    python scripts/debug_boundary.py models/boundary_yolov8.pt videos/my_clip_clean.mp4
"""
import sys
import cv2
from ultralytics import YOLO

model_path = sys.argv[1] if len(sys.argv) > 1 else "models/boundary_yolov8.pt"
video = sys.argv[2] if len(sys.argv) > 2 else "videos/my_clip_clean.mp4"

m = YOLO(model_path)
print("model classes:", m.names)

cap = cv2.VideoCapture(video)
if not cap.isOpened():
    raise SystemExit(f"Could not open video: {video}")
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print("video frames:", n if n > 0 else "unknown")

for fr in [50, 100, 150, 181, 200, 250, 300, 350]:
    if fr >= n:
        continue
    cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
    ok, f = cap.read()
    if not ok:
        continue
    r = m.predict(f, conf=0.05, verbose=False)[0]
    dets = []
    if r.boxes is not None:
        for b in r.boxes:
            class_id = int(b.cls[0])
            class_name = m.names.get(class_id, str(class_id)) if isinstance(m.names, dict) else m.names[class_id]
            dets.append((class_name, round(float(b.conf[0]), 2)))
    print(f"frame {fr}: {dets}")

cap.release()

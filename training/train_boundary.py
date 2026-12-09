"""
Train a boundary-rope model with Ultralytics YOLO.

Run on a machine with a GPU (Colab free tier is fine):
    pip install ultralytics
    python training/train_boundary.py --data training/boundary.yaml --epochs 100

Task choice:
  --seg   instance segmentation (mask of the rope) - best for a curved rope
  default object detection (bounding boxes)         - simpler, good enough

Output weights land in runs/segment/train*/weights/best.pt (or runs/detect/...).
Copy best.pt to models/boundary_yolov8.pt and use:
    python scripts/analyse_catch_fullauto.py my_video.mp4 --boundary-model models/boundary_yolov8.pt
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="training/boundary.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seg", action="store_true", help="train segmentation instead of detection")
    ap.add_argument("--base", default="", help="base weights (default: models/yolov8n-seg.pt or models/yolov8n.pt)")
    args = ap.parse_args()

    base = args.base or str(ROOT / "models" / ("yolov8n-seg.pt" if args.seg else "yolov8n.pt"))
    model = YOLO(base)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, patience=30)
    print("Done. Best weights are in runs/*/train*/weights/best.pt")


if __name__ == "__main__":
    main()

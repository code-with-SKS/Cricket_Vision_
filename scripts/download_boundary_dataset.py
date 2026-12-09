"""Download the public Roboflow Boundary + Cricket v3 dataset as YOLOv8 data."""
from getpass import getpass
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "training" / "datasets"


def main():
    try:
        from roboflow import Roboflow
    except ImportError:
        raise SystemExit(
            "Roboflow SDK is missing. Install it with:\n"
            r"  .\.venv\Scripts\python.exe -m pip install roboflow"
        )

    api_key = getpass("Paste your Roboflow private API key (input stays hidden): ").strip()
    if not api_key:
        raise SystemExit("No API key entered; dataset download cancelled.")

    DEST.mkdir(parents=True, exist_ok=True)
    os.chdir(DEST)
    print("Downloading Boundary + Cricket dataset v3 in YOLOv8 format...")
    project = Roboflow(api_key=api_key).workspace("pirai-hgb3d").project("boundary-cricket")
    dataset = project.version(3).download("yolov8")
    print(f"Dataset downloaded to: {getattr(dataset, 'location', DEST)}")
    print("Keep the dataset's CC BY 4.0 attribution with the training data.")


if __name__ == "__main__":
    main()

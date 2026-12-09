"""Check core app dependencies and optional analysis features."""
from __future__ import annotations

import importlib
import platform
import sys


def available(module: str, package: str | None = None) -> bool:
    try:
        loaded = importlib.import_module(module)
    except Exception as exc:
        print(f"  MISSING  {module} (install: {package or module}; {exc})")
        return False
    version = getattr(loaded, "__version__", "installed")
    print(f"  OK       {module} {version}")
    return True


def main() -> int:
    print(f"Python {sys.version.split()[0]} | {platform.system()} {platform.machine()}")
    print("\nRequired to start the web app:")
    core_ok = all((
        available("cv2", "opencv-python"),
        available("numpy"),
        available("flask"),
    ))

    print("\nAnalysis features (install requirements.txt for the complete set):")
    available("ultralytics")
    available("matplotlib")
    available("imageio_ffmpeg", "imageio-ffmpeg")
    available("inference_sdk", "inference-sdk")

    if core_ok:
        print("\nWEB APP READY. Feature availability is shown above.")
        return 0
    print("\nWEB APP DEPENDENCIES MISSING. Run: python -m pip install -r requirements.txt")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

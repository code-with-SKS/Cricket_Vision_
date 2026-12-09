"""
Pluggable boundary-rope detector.

Two backends, both returning a boundary LINE (p1, p2) in frame pixels:
  * RoboflowBoundary  - calls a hosted Roboflow model that has a "boundary line"
                        class (e.g. model id "boundary-cricket/3"). Needs an API key.
  * LocalBoundary     - runs a local Ultralytics model (.pt) trained for the
                        boundary class.

Either backend makes the pipeline fully automatic: no polygon, no frame from you.
"""
from typing import List, Optional, Tuple

import numpy as np


def _line_from_points(pts: List[Tuple[float, float]]) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Fit a line to boundary points; return two far-apart endpoints."""
    if len(pts) < 2:
        return None
    P = np.array(pts, dtype=np.float64)
    c = P.mean(axis=0)
    u, s, vt = np.linalg.svd(P - c)
    d = vt[0]
    t = (P - c) @ d
    a = c + d * t.min()
    b = c + d * t.max()
    return (tuple(a), tuple(b))


class RoboflowBoundary:
    def __init__(self, api_key: str, model_id: str = "boundary-cricket/3",
                 class_name: str = "boundary line", url: str = "https://serverless.roboflow.com"):
        from inference_sdk import InferenceHTTPClient
        self.client = InferenceHTTPClient(api_url=url, api_key=api_key)
        self.model_id = model_id
        self.class_name = class_name.lower()

    def line(self, frame):
        res = self.client.infer(frame, model_id=self.model_id)
        preds = res.get("predictions", []) if isinstance(res, dict) else []
        pts = []
        for p in preds:
            if self.class_name in str(p.get("class", "")).lower():
                pts.append((p["x"], p["y"]))
        return _line_from_points(pts)


class LocalBoundary:
    def __init__(self, model_path: str, class_names=None, conf: float = 0.25):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.class_names = [c.lower() for c in class_names] if class_names else None
        self.conf = conf
        self.last_contour = None

    def line(self, frame):
        import cv2

        self.last_contour = None
        r = self.model.predict(frame, conf=self.conf, verbose=False)[0]
        names = r.names if hasattr(r, "names") else {}

        # A segmentation checkpoint gives an actual rope mask. Keep its
        # contour for drawing, and fit a line to the contour only for callers
        # that still need the legacy two-point boundary interface.
        masks = getattr(r, "masks", None)
        if masks is not None and getattr(r, "boxes", None) is not None:
            mask_data = masks.data.cpu().numpy()
            scored = []
            for i, box in enumerate(r.boxes):
                cls_id = int(box.cls[0])
                cls = names.get(cls_id, "") if names else ""
                if self.class_names and not any(c in cls.lower() for c in self.class_names):
                    continue
                score = float(box.conf[0])
                if score < self.conf or i >= len(mask_data):
                    continue
                scored.append((score, mask_data[i]))

            if scored:
                _, raw_mask = max(scored, key=lambda item: item[0])
                h, w = frame.shape[:2]
                mask = cv2.resize(raw_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                binary = (mask > 0).astype(np.uint8)
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    contour = max(contours, key=cv2.contourArea)
                    if len(contour) >= 2:
                        self.last_contour = contour.astype(np.int32)
                        points = [tuple(map(float, p)) for p in contour.reshape(-1, 2)]
                        fitted = _line_from_points(points)
                        if fitted is not None:
                            return fitted

        pts = []
        boxes = []
        for b in r.boxes or []:
            cls = names.get(int(b.cls[0]), "") if names else ""
            if self.class_names and not any(c in cls.lower() for c in self.class_names):
                continue
            xy = b.xyxy[0].tolist()
            boxes.append(xy)
            pts.append(((xy[0] + xy[2]) / 2, (xy[1] + xy[3]) / 2))
        fitted = _line_from_points(pts)
        if fitted is not None:
            return fitted
        # A single detection still gives a useful approximate rope direction.
        # Use the long axis through the box center, as the web workflow does.
        if boxes:
            x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            if (x2 - x1) >= (y2 - y1):
                cy = (y1 + y2) / 2
                return (x1, cy), (x2, cy)
            cx = (x1 + x2) / 2
            return (cx, y1), (cx, y2)
        return None


def signed_side(line, point) -> float:
    """Which side of the line a point is on (sign tells you)."""
    (x1, y1), (x2, y2) = line
    px, py = point
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)

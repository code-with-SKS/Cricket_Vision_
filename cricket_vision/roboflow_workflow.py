"""
Client for a Roboflow WORKFLOW that detects cricket ball + boundary rope + fielder.

Response shape (from the user's workflow):
{
  "outputs": [
    {"predictions": {"image": {...}, "predictions": [
        {"x":..,"y":..,"width":..,"height":..,"confidence":..,"class_id":..,"class":"fielder"},
        {"class":"cricket ball"}, {"class":"boundary rope"} ]},
     "error_status": false}
  ]
}
x,y are the BOX CENTRE; width,height are the box size.
"""
import base64
import json
import math
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2

ENDPOINT = "https://serverless.roboflow.com/infer/workflows/{ws}/{wf}"


@dataclass
class Det:
    cls: str
    x: float
    y: float
    w: float
    h: float
    conf: float

    @property
    def area(self):
        return self.w * self.h

    @property
    def foot(self):
        """bottom-centre of the box (proxy for the fielder's feet)."""
        return (self.x, self.y + self.h / 2.0)


class RoboflowWorkflow:
    def __init__(self, api_key: str, workspace: str, workflow_id: str, timeout: int = 90):
        if not api_key or not api_key.strip():
            raise ValueError("A Roboflow API key is required")
        if not workspace or not workflow_id:
            raise ValueError("Roboflow workspace and workflow ID are required")
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        self.key = api_key.strip()
        self.ws = workspace.strip()
        self.wf = workflow_id.strip()
        self.timeout = timeout

    def _post(self, b64: str) -> dict:
        url = ENDPOINT.format(ws=self.ws, wf=self.wf)
        body = json.dumps({"api_key": self.key,
                           "inputs": {"image": {"type": "base64", "value": b64}}}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def predict(self, frame) -> List[Det]:
        ok, buf = cv2.imencode(".jpg", frame)
        if not ok:
            raise ValueError("Could not encode video frame for Roboflow")
        b64 = base64.b64encode(buf).decode()
        data = self._post(b64)
        if not isinstance(data, dict):
            raise ValueError("Roboflow returned an invalid response")
        preds = []
        outputs = data.get("outputs", [])
        if not isinstance(outputs, list):
            raise ValueError("Roboflow response 'outputs' must be a list")
        for out in outputs:
            if not isinstance(out, dict):
                continue
            if out.get("error_status"):
                raise RuntimeError(f"Roboflow workflow error: {out.get('error') or out.get('error_status')}")
            inner = out.get("predictions", {})
            items = inner.get("predictions", []) if isinstance(inner, dict) else []
            for p in items:
                try:
                    cls = str(p.get("class", "")).strip().lower()
                    x, y = float(p["x"]), float(p["y"])
                    w, h = float(p["width"]), float(p["height"])
                    conf = float(p.get("confidence", 1.0))
                except (KeyError, TypeError, ValueError, AttributeError):
                    continue
                if cls and all(math.isfinite(v) for v in (x, y, w, h, conf)) and w > 0 and h > 0:
                    preds.append(Det(cls, x, y, w, h, conf))
        return preds

    # helpers -----------------------------------------------------------------
    @staticmethod
    def pick(preds: List[Det], name: str) -> Optional[Det]:
        cands = [p for p in preds if name in p.cls]
        if not cands:
            return None
        return max(cands, key=lambda d: d.area)

    @staticmethod
    def rope_line(rope: Det) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """A boundary-rope box -> a line along its long axis."""
        if rope.h >= rope.w:                      # vertical-ish rope
            return ((rope.x, rope.y - rope.h / 2), (rope.x, rope.y + rope.h / 2))
        return ((rope.x - rope.w / 2, rope.y), (rope.x + rope.w / 2, rope.y))


def signed_side(line, point) -> float:
    (x1, y1), (x2, y2) = line
    px, py = point
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)

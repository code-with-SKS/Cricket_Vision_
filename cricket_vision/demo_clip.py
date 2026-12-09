"""
Synthetic demo clip generator.

Because a real cricket clip isn't bundled, this renders short, clean
"recorded footage" stand-ins so the whole pipeline can be demonstrated
end-to-end: a green field, a visible boundary rope, and a red ball that
travels across (or stays inside) the rope. A fielder blob briefly occludes
the ball so you can see the tracker coast instead of losing it.

The generated clip is a TEST HARNESS, not evidence of accuracy on real
footage. Swap it for a real video to evaluate the system properly.
"""
import os
from typing import Callable, List, Tuple

import cv2
import numpy as np

W, H = 960, 540
FPS = 25
N_FRAMES = 120

# Field polygon: inside = in play. The visible top edge is the boundary rope.
BOUNDARY_POLYGON: List[Tuple[float, float]] = [
    (0, 320), (960, 180), (960, 540), (0, 540),
]


# --- ball trajectories ------------------------------------------------- #
def traj_outside(t: float) -> Tuple[float, float]:
    """Rises from lower-left, crosses the rope into the stands -> OUT."""
    x = 280 + (780 - 280) * t
    y = 480 - 360 * t + 120 * (t - 0.5) ** 2
    return x, y


def traj_inside(t: float) -> Tuple[float, float]:
    """Rises toward the rope but falls short of it -> stays IN."""
    x = 300 + (640 - 300) * t
    y = 480 - (480 - 270) * t
    return x, y


def _grass_background() -> np.ndarray:
    base = np.zeros((H, W, 3), np.uint8)
    base[:, :] = (48, 120, 48)                      # dark green
    grad = np.linspace(0, 30, H).reshape(-1, 1, 1)
    base = np.clip(base.astype(np.int16) + grad, 0, 255).astype(np.uint8)
    noise = np.random.randint(-8, 9, (H, W, 3), dtype=np.int16)
    return np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def make_demo_clip(
    path: str,
    trajectory: Callable[[float], Tuple[float, float]] = traj_outside,
    caption: str = "SYNTHETIC DEMO FOOTAGE",
    seed: int = 7,
) -> str:
    np.random.seed(seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, FPS, (W, H))
    bg = _grass_background()

    for i in range(N_FRAMES):
        frame = bg.copy()
        t = i / (N_FRAMES - 1)

        # boundary rope
        pts = np.array(BOUNDARY_POLYGON, np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], True, (245, 245, 245), 4)

        # ball: solid disc with a subtle highlight (a clean, high-contrast target)
        bx, by = trajectory(t)
        cv2.circle(frame, (int(bx), int(by)), 9, (40, 40, 235), -1)
        cv2.circle(frame, (int(bx) - 3, int(by) - 3), 3, (90, 90, 250), -1)

        # fielder drawn AFTER the ball so it briefly OCCLUDES it near the rope
        fielder_center = (500, 300)
        cv2.circle(frame, fielder_center, 34, (70, 70, 90), -1)
        cv2.circle(frame, (fielder_center[0], fielder_center[1] - 40), 18, (90, 90, 110), -1)

        cv2.putText(frame, caption, (12, H - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (245, 245, 245), 2)
        writer.write(frame)

    writer.release()
    return path


if __name__ == "__main__":
    make_demo_clip("output/demo_clip.mp4")
    print("wrote output/demo_clip.mp4")

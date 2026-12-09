"""
Demo 2 - weight-transfer / movement analysis on synthetic keypoints.

Real pose estimation needs MediaPipe + full-body footage. This script feeds a
synthetic keypoint sequence through the analyzer so you can see the phase
split, direction call and transfer timing, and saves a chart.

Run:  python scripts/demo_movement.py
"""
import os
import sys

import numpy as np 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cricket_vision.pose import WeightTransferAnalyzer

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
N = 60


def synthetic_keypoints():
    rng = np.random.default_rng(3)
    frames = []
    for i in range(N):
        t = i / (N - 1)
        shift = 70 / (1 + np.exp(-10 * (t - 0.5)))      # back foot -> front foot
        hip_x = 300 + shift + rng.normal(0, 1.2)
        kp = {
            "left_shoulder": (hip_x - 20, 160), "right_shoulder": (hip_x + 20, 160),
            "left_hip": (hip_x - 12, 250), "right_hip": (hip_x + 12, 250),
            "left_knee": (hip_x - 10, 330), "right_knee": (hip_x + 14, 330),
            "left_ankle": (hip_x - 8, 410), "right_ankle": (hip_x + 22, 410),
        }
        frames.append((i, kp))
    return frames


def main():
    os.makedirs(OUT, exist_ok=True)
    analysis = WeightTransferAnalyzer().analyse(synthetic_keypoints())

    print("=" * 52)
    print("Movement / weight-transfer (synthetic demo)")
    print("=" * 52)
    print(f"available          : {analysis.available}")
    print(f"transfer direction : {analysis.transfer_direction}")
    print(f"transfer frame     : {analysis.transfer_frame}")
    print(f"note               : {analysis.note}")
    print("=" * 52)

    idx = [f for f, _ in analysis.com_series]
    com = [c for _, c in analysis.com_series]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=130)
    ax.plot(idx, com, color="#1f77b4", lw=2.5, label="hip centre-of-mass proxy (px)")
    n = len(idx)
    third = max(1, n // 3)
    ax.axvspan(idx[0], idx[third], color="#cfe3ff", alpha=0.6)
    ax.axvspan(idx[third], idx[min(2*third, n-1)], color="#ffe9b0", alpha=0.6)
    ax.axvspan(idx[min(2*third, n-1)], idx[-1], color="#d9f5d0", alpha=0.6)
    for x, lab in [(idx[0]+idx[third])/2, "preparation"], \
                  [(idx[third]+idx[min(2*third, n-1)])/2, "movement"], \
                  [(idx[min(2*third, n-1)]+idx[-1])/2, "execution"]:
        ax.text(x, max(com) + 3, lab, ha="center", fontsize=9)
    if analysis.transfer_frame is not None:
        ax.axvline(analysis.transfer_frame, color="crimson", ls="--", lw=1.8)
        ax.text(analysis.transfer_frame + 1, max(com) - 2,
                f"transfer @f{analysis.transfer_frame}", color="crimson", fontsize=9)
    ax.set_xlabel("frame")
    ax.set_ylabel("horizontal hip position (px)")
    ax.set_title(f"Weight-transfer analysis (heuristic) - direction: {analysis.transfer_direction}")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "movement_analysis.png"))
    print(f"Chart written to: {os.path.join(OUT, 'movement_analysis.png')}")


if __name__ == "__main__":
    main()
    
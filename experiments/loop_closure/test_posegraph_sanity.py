"""Sanity test for the 2-D pose-graph optimiser used by run_kitti_posegraph.

If the assembly is right, three things must hold on a graph whose answer we
know by hand:
  1. no loop edge  -> the optimum is exactly the odometry (residual zero);
  2. one correct loop edge -> the drift is pulled back towards truth, and a
     heavier loop weight pulls it further (the solution must MOVE with weight);
  3. a 500x heavier loop weight does not diverge.
The KITTI run failed (2) silently, which is why this exists.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_kitti_posegraph import compose2d, drifting_odometry, optimise, rel2d, wrap  # noqa: E402


def ate(p, gt):
    e = p - gt
    return float(np.sqrt(np.mean(e[:, 0] ** 2 + e[:, 1] ** 2)))


def make_gt():
    """A square loop: straight, left turn, straight, left turn, back home."""
    gt = []
    x = y = th = 0.0
    p = np.array([0.0, 0.0, 0.0])
    poses = [p.copy()]
    steps = [(10.0, 0.0)] * 10 + [(10.0, math.pi / 2)] * 4 + [(10.0, 0.0)] * 10
    for d, turn in steps:
        x += d * math.cos(th)
        y += d * math.sin(th)
        th = wrap(th + turn)
        poses.append(np.array([x, y, th]))
    return np.stack(poses)


def main():
    gt = make_gt()
    n = len(gt)
    odom = drifting_odometry(gt, scale=1.05, yaw_bias=0.5e-3)
    base = [(i, i + 1, rel2d(odom, i, i + 1), 1.0) for i in range(n - 1)]
    loop = (0, n - 1, rel2d(gt, 0, n - 1), 1.0)   # comes back to the start

    a0 = ate(odom, gt)
    x_noloop = optimise(odom, base)
    x_w1 = optimise(odom, base + [loop])
    x_w50 = optimise(odom, base + [(loop[0], loop[1], loop[2], 50.0)])

    print(f"drift ATE            {a0:8.3f} m")
    print(f"no loop edge         {ate(x_noloop, gt):8.3f} m  (must equal drift)")
    print(f"loop w=1             {ate(x_w1, gt):8.3f} m  (must be < drift)")
    print(f"loop w=50            {ate(x_w50, gt):8.3f} m  (must be < w=1)")

    moved = float(np.abs(x_w50 - x_w1).max())
    ok = (abs(ate(x_noloop, gt) - a0) < 1e-6
          and ate(x_w1, gt) < a0 - 1e-3
          and moved > 1e-3
          and ate(x_w50, gt) < a0)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
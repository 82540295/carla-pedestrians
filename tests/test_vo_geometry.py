"""Synthetic scene with a known answer for the VO geometry.

Purpose: make the two silent failures of run_mono_vo2.py impossible to repeat.
If triangulate_pair cannot recover points it was handed, and pose_from_points
cannot recover a pose it was handed, then no amount of keyframe bookkeeping will
save the pipeline --- that is the first thing to check, not the last.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "vo"))
from geometry import pose_from_points, project, sim3_ate, triangulate_pair  # noqa: E402

K = np.array([[500.0, 0, 320.0], [0, 500.0, 240.0], [0, 0, 1]])


def look_forward(translation, yaw_deg=0.0):
    th = math.radians(yaw_deg)
    R = np.array([[math.cos(th), 0, math.sin(th)],
                  [0, 1, 0],
                  [-math.sin(th), 0, math.cos(th)]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = translation
    return T


class TestGeometry(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        z = rng.uniform(8, 25, 200)
        x = rng.uniform(-4, 4, 200)
        y = rng.uniform(-1.5, 1.5, 200)
        self.X = np.stack([x, y, z], 1)
        self.p1 = look_forward([0, 0, 0])
        self.p2 = look_forward([1.2, 0, 0], yaw_deg=2.0)
        self.kp1 = project(K, self.p1, self.X)
        self.kp2 = project(K, self.p2, self.X)

    def test_triangulation_recovers_points(self):
        Xw, keep = triangulate_pair(K, self.p1, self.p2, self.kp1, self.kp2)
        self.assertGreater(keep.sum(), 150, f"only {keep.sum()} of 200 kept")
        err = np.linalg.norm(Xw - self.X[keep], axis=1).max()
        self.assertLess(err, 1e-6)

    def test_pnp_recovers_pose(self):
        out = pose_from_points(K, self.X, self.kp2)
        self.assertIsNotNone(out, "PnP returned nothing on exact correspondences")
        R, t, n = out
        self.assertGreater(n, 150)
        t_err = np.linalg.norm(t - self.p2[:3, 3])
        self.assertLess(t_err, 0.05)
        R_err = np.degrees(np.arccos(np.clip((np.trace(R.T @ self.p2[:3, :3]) - 1) / 2, -1, 1)))
        self.assertLess(R_err, 1.0)

    def test_low_parallax_is_rejected(self):
        p_far = look_forward([0.02, 0, 0])
        kp2 = project(K, p_far, self.X)
        _, keep = triangulate_pair(K, self.p1, p_far, self.kp1, kp2)
        self.assertLess(keep.sum(), 40, "a 2 cm baseline should not pass the gates")

    def test_sim3_ate_zero_for_identical(self):
        X = self.X[:, :3]
        self.assertAlmostEqual(sim3_ate(X, X), 0.0, places=6)

    def test_sim3_ate_recovers_a_similarity(self):
        # a trajectory that is an exact rotated, scaled, shifted copy must score
        # zero; the old implementation rotated the estimate the wrong way and
        # reported 5.8 for this case.
        a = np.random.default_rng(0).normal(size=(50, 3))
        th = 0.9
        R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        b = 2.7 * a @ R.T + np.array([3.0, -1.0, 0.5])
        self.assertLess(sim3_ate(a, b), 1e-9)


if __name__ == "__main__":
    unittest.main()

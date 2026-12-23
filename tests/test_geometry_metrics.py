"""Unit tests for bilm.geometry and bilm.metrics on synthetic trajectories."""
import unittest

import numpy as np

from bilm import geometry, metrics


def _trajectory(n=400, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 4.0 * np.pi, n)
    gt = np.column_stack([3.0 * np.cos(t), 2.0 * np.sin(t), 0.15 * t])
    noise = 1e-3 * rng.standard_normal(gt.shape)
    return gt, gt + noise


def _random_rotation(seed=1):
    q = np.random.default_rng(seed).standard_normal(4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class TestUmeyama(unittest.TestCase):
    def test_sim3_recovers_exact_similarity(self):
        gt, _ = _trajectory()
        R = _random_rotation()
        s_true, t_true = 1.7, np.array([3.0, -2.0, 0.5])
        # src = inverse similarity of gt: est such that s*(est@R.T)+t == gt
        est = ((gt - t_true) @ R) / s_true
        aligned, info = geometry.sim3_align(est, gt)
        self.assertAlmostEqual(info["scale"], s_true, places=6)
        self.assertLess(metrics.ate_rmse(aligned, gt), 1e-8)
        self.assertLess(metrics.terminal_drift_pct(aligned, gt), 1e-8)

    def test_se3_does_not_absorb_scale(self):
        gt, _ = _trajectory()
        est = gt * 2.0  # pure scale error, no rotation / translation
        aligned_se3, _ = geometry.se3_align(est, gt)
        self.assertGreater(metrics.ate_rmse(aligned_se3, gt), 1.0)
        aligned_sim3, info = geometry.sim3_align(est, gt)
        self.assertAlmostEqual(info["scale"], 0.5, places=6)
        self.assertLess(metrics.ate_rmse(aligned_sim3, gt), 1e-8)

    def test_se3_recovers_exact_rigid_motion(self):
        gt, _ = _trajectory()
        R = _random_rotation(seed=7)
        t = np.array([-1.0, 4.0, 2.0])
        est = (gt - t) @ R  # rigid inverse
        aligned, _ = geometry.se3_align(est, gt)
        self.assertLess(metrics.ate_rmse(aligned, gt), 1e-8)


class TestMetrics(unittest.TestCase):
    def test_path_length_of_straight_line(self):
        pts = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [3.0, 4.0, 12.0]])
        self.assertAlmostEqual(geometry.path_length(pts), 17.0, places=9)

    def test_drift_definition(self):
        gt = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])  # length 3
        est = gt.copy()
        est[-1] = [3.0, 0.9]  # terminal error 0.9 -> 0.9/3*100 = 30 %
        self.assertAlmostEqual(metrics.terminal_drift_pct(est, gt), 30.0, places=9)

    def test_anchored_caliber_uses_only_anchor_frames(self):
        gt, _ = _trajectory()
        est = gt * 1.5  # constant scale: anchor fit recovers the exact transform
        res = metrics.anchored_metrics(est, gt, anchor=100)
        self.assertLess(res["terminal"], 1e-6)
        self.assertLess(res["rmse"], 1e-6)

    def test_evaluate_field_names(self):
        gt, est = _trajectory()
        out = metrics.evaluate(est, gt)
        self.assertEqual(
            set(out), {"se3_rmse", "se3_drift", "sim3_rmse", "sim3_drift", "sim3_fitted_scale"}
        )


if __name__ == "__main__":
    unittest.main()
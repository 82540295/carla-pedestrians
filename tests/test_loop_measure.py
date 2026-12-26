"""Pin down the loop-measurement convention on a scene with a known answer.

The trajectory loop work kept producing measured displacements that were a third
of the true length, or effectively zero, depending on which pinhole convention
was used. Rather than guess once more, this builds two cameras and a cloud of
points whose projections are exactly known, triangulates that cloud the way the
experiment does, and then asks PnP where a third camera stands.

If this passes, the geometry module and the PnP convention are right and the bug
is in the experiment's wiring. If it fails, the assertion says which step.
"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "vo"))
from geometry import project, triangulate_pair  # noqa: E402

K = np.array([[370.0, 0, 320.0], [0, 370.0, 95.0], [0, 0, 1]])
P1 = np.eye(4)
P2 = np.eye(4)
P2[:3, 3] = [1.6, 0.0, 0.0]
PJ = np.eye(4)
PJ[:3, 3] = [2.5, 0.3, 0.0]


def make_scene():
    rng = np.random.default_rng(7)
    Xw = np.stack([rng.uniform(-3, 3, 200), rng.uniform(-1, 1, 200), rng.uniform(6, 30, 200)], 1)
    kp1 = np.array([project(K, P1, p[None])[0] for p in Xw])
    kp2 = np.array([project(K, P2, p[None])[0] for p in Xw])
    kpj = np.array([project(K, PJ, p[None])[0] for p in Xw])
    return Xw, kp1, kp2, kpj


class TestLoopMeasure(unittest.TestCase):
    def test_triangulation_recovers_the_cloud(self):
        Xw, kp1, kp2, _ = make_scene()
        rec, keep = triangulate_pair(K, P1, P2, kp1, kp2)
        self.assertGreater(keep.sum(), 150)
        err = np.linalg.norm(rec - Xw[keep], axis=1)
        self.assertLess(float(np.median(err)), 1e-3)

    def test_pnp_places_the_third_camera_where_it_belongs(self):
        Xw, kp1, kp2, kpj = make_scene()
        rec, keep = triangulate_pair(K, P1, P2, kp1, kp2)
        obj = rec
        img = kpj[keep]
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, img, K, None, flags=cv2.SOLVEPNP_ITERATIVE,
            reprojectionError=1.0, iterationsCount=1000, confidence=0.999)
        self.assertTrue(ok)
        R, _ = cv2.Rodrigues(rvec)
        # world-to-camera: X_c = R X_w + t, so the camera centre is -R^T t
        centre = -R.T @ tvec.ravel()
        self.assertLess(float(np.linalg.norm(centre - PJ[:3, 3])), 1e-2)

    def test_displacement_from_tvec_matches_truth(self):
        """What the experiment should have measured: centre difference."""
        Xw, kp1, kp2, kpj = make_scene()
        rec, keep = triangulate_pair(K, P1, P2, kp1, kp2)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            rec, kpj[keep], K, None, flags=cv2.SOLVEPNP_ITERATIVE,
            reprojectionError=1.0, iterationsCount=1000, confidence=0.999)
        R, _ = cv2.Rodrigues(rvec)
        disp = (-R.T @ tvec.ravel()) - P1[:3, 3]
        truth = PJ[:3, 3] - P1[:3, 3]
        self.assertLess(float(np.linalg.norm(disp - truth)), 1e-2)
        # and the raw tvec is not a displacement, which is how the third-of-length
        # bias got into the experiment
        self.assertGreater(float(np.linalg.norm(tvec.ravel() - truth)), 0.5)


if __name__ == "__main__":
    unittest.main()
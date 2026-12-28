"""Unit tests for bilm.gates: loop-verification rule and patch-agreement statistics."""
import unittest

import numpy as np

from bilm import gates


class TestVerdict(unittest.TestCase):
    def _good(self, **kw):
        base = dict(
            similarity=0.95,
            streak=20,
            heading_diff_deg=5.0,
            separation_frames=500,
            cumulative_budget_m=10.0,
            inlier_share=0.6,
        )
        base.update(kw)
        return gates.Candidate(**base)

    def test_accepts_good_candidate(self):
        ok, reason = gates.verdict(self._good())
        self.assertTrue(ok)
        self.assertEqual(reason, "accept")

    def test_rejects_low_similarity(self):
        self.assertEqual(gates.verdict(self._good(similarity=0.935)), (False, "similarity"))

    def test_rejects_short_streak(self):
        self.assertEqual(gates.verdict(self._good(streak=14)), (False, "persistence"))

    def test_rejects_heading(self):
        self.assertEqual(gates.verdict(self._good(heading_diff_deg=-61.0)), (False, "heading"))
        self.assertTrue(gates.verdict(self._good(heading_diff_deg=60.0))[0])

    def test_rejects_small_separation(self):
        self.assertEqual(gates.verdict(self._good(separation_frames=299)), (False, "separation"))

    def test_rejects_over_budget(self):
        self.assertEqual(gates.verdict(self._good(cumulative_budget_m=36.0)), (False, "budget"))

    def test_rejects_geometry(self):
        self.assertEqual(gates.verdict(self._good(inlier_share=0.065)), (False, "geometry"))
        # the deployed ORB inlier share floor is 0.10; 0.30 is the patch-agreement gate
        self.assertEqual(gates.verdict(self._good(inlier_share=0.09)), (False, "geometry"))
        self.assertTrue(gates.verdict(self._good(inlier_share=0.10))[0])
        # geometry check not run -> no rejection on that term
        self.assertTrue(gates.verdict(self._good(inlier_share=None))[0])


class TestStatistics(unittest.TestCase):
    def test_cosine_similarity(self):
        self.assertAlmostEqual(gates.cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(gates.cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)
        self.assertEqual(gates.cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0)

    def test_pool_patch_tokens_is_unit_norm_mean(self):
        patches = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        desc = gates.pool_patch_tokens(patches)
        self.assertAlmostEqual(float(np.linalg.norm(desc)), 1.0, places=9)
        expected = patches.mean(axis=0)
        expected = expected / np.linalg.norm(expected)
        np.testing.assert_allclose(desc, expected)

    def test_patch_agreement_matches_hand_count(self):
        a = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        b = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        # rows 0, 1 agree (cos=1); rows 2, 3 disagree (cos=0)
        self.assertAlmostEqual(gates.patch_agreement(a, b, threshold=0.9), 0.5)

    def test_raised_cosine_ramp_endpoints(self):
        frames = np.array([0.0, 50.0, 75.0, 100.0])
        ramp = gates.raised_cosine_ramp(frames, event_frame=50, width=50)
        np.testing.assert_allclose(ramp, [0.0, 0.0, 0.5, 1.0], atol=1e-12)


def _scene(seed: int, size=(120, 160)) -> np.ndarray:
    """Deterministic multi-blob image; enough corners for ORB at 160x120."""
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.zeros((h, w), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(30):
        cy, cx = rng.integers(10, h - 10), rng.integers(10, w - 10)
        r = rng.integers(3, 9)
        img[((yy - cy) ** 2 + (xx - cx) ** 2) < r * r] = rng.integers(180, 256)
    img = (0.7 * img + 0.3 * rng.normal(128, 20, size=(h, w))).clip(0, 255).astype(np.uint8)
    return img


class TestOrbGate(unittest.TestCase):
    """The geometric gate has a single implementation shared by both tables."""

    def test_identical_frames_are_all_inliers(self):
        img = _scene(0)
        n, share = gates.orb_match_stats(img, img)
        self.assertGreaterEqual(n, 8)
        self.assertGreater(share, 0.9)

    def test_translated_scene_keeps_high_inlier_share(self):
        img = _scene(1)
        shifted = np.roll(img, 6, axis=1)
        _, share = gates.orb_match_stats(img, shifted)
        self.assertGreater(share, 0.8)

    def test_unrelated_scenes_score_low(self):
        _, share = gates.orb_match_stats(_scene(2), _scene(3))
        self.assertLess(share, 0.3)

    def test_blank_frame_is_a_refusal(self):
        blank = np.full((120, 160), 128, dtype=np.uint8)
        self.assertEqual(gates.orb_match_stats(blank, _scene(4)), (0, 0.0))

    def test_precomputed_features_match_detection(self):
        import cv2

        a, b = _scene(5), _scene(5)
        orb = cv2.ORB_create(1000)
        fa, fb = orb.detectAndCompute(a, None), orb.detectAndCompute(b, None)
        detected = gates.orb_match_stats(a, b)
        precomputed = gates.orb_match_stats(None, None, features_a=fa, features_b=fb)
        self.assertEqual(detected[0], precomputed[0])
        self.assertAlmostEqual(detected[1], precomputed[1], places=9)

    def test_share_only_wrapper_agrees(self):
        a, b = _scene(6), _scene(7)
        self.assertAlmostEqual(
            gates.orb_inlier_share(a, b), gates.orb_match_stats(a, b)[1], places=12
        )


if __name__ == "__main__":
    unittest.main()
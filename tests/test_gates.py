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


if __name__ == "__main__":
    unittest.main()
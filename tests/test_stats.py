"""Unit tests for :mod:`bilm.stats`."""

import unittest

import numpy as np

from bilm import stats


class TestSummarize(unittest.TestCase):
    def test_basic(self):
        s = stats.summarize([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(s["n"], 4)
        self.assertAlmostEqual(s["mean"], 2.5)
        self.assertAlmostEqual(s["std"], float(np.std([1, 2, 3, 4], ddof=1)))
        self.assertAlmostEqual(s["median"], 2.5)
        self.assertEqual((s["min"], s["max"]), (1.0, 4.0))

    def test_nan_dropped_and_empty(self):
        s = stats.summarize([1.0, np.nan, 3.0])
        self.assertEqual(s["n"], 2)
        self.assertAlmostEqual(s["mean"], 2.0)
        e = stats.summarize([])
        self.assertEqual(e["n"], 0)
        self.assertTrue(np.isnan(e["mean"]))

    def test_single_value_std_is_nan(self):
        s = stats.summarize([7.0])
        self.assertEqual(s["n"], 1)
        self.assertTrue(np.isnan(s["std"]))


class TestPairedWilcoxon(unittest.TestCase):
    def test_six_of_six_same_direction_is_minimal_p(self):
        a = [10.0, 12.0, 9.0, 11.0, 13.0, 8.0]
        b = [20.0, 25.0, 19.0, 21.0, 30.0, 18.0]
        r = stats.paired_wilcoxon(a, b, alternative="less")
        self.assertEqual(r["n"], 6)
        self.assertEqual(r["n_a_lt_b"], 6)
        self.assertAlmostEqual(r["p"], 1.0 / 64.0, places=6)
        self.assertAlmostEqual(r["mean_diff"], float(np.mean(np.subtract(a, b))))

    def test_two_sided_is_twice_one_sided(self):
        a = [10.0, 12.0, 9.0, 11.0, 13.0, 8.0]
        b = [20.0, 25.0, 19.0, 21.0, 30.0, 18.0]
        p1 = stats.paired_wilcoxon(a, b, alternative="less")["p"]
        p2 = stats.paired_wilcoxon(a, b, alternative="two-sided")["p"]
        self.assertAlmostEqual(p2, 2.0 * p1, places=9)

    def test_mixed_signs_are_not_significant(self):
        a = [1.0, -2.0, 3.0, -1.0, 2.0]
        b = np.zeros(5)
        r = stats.paired_wilcoxon(a, b, alternative="less")
        self.assertEqual(r["n_a_lt_b"], 2)
        self.assertGreater(r["p"], 0.5)

    def test_all_zero_and_shape_mismatch(self):
        r = stats.paired_wilcoxon([1.0, 2.0], [1.0, 2.0])
        self.assertTrue(np.isnan(r["p"]))
        with self.assertRaises(ValueError):
            stats.paired_wilcoxon([1.0, 2.0], [1.0, 2.0, 3.0])


class TestBootstrap(unittest.TestCase):
    def test_deterministic_and_brackets_median(self):
        d = [-5.0, -4.0, -3.0, -2.0, -1.0, 100.0]
        c1 = stats.bootstrap_median_ci(d, n_boot=2000, seed=0)
        c2 = stats.bootstrap_median_ci(d, n_boot=2000, seed=0)
        self.assertEqual(c1, c2)
        self.assertLessEqual(c1["lo"], c1["hi"])
        self.assertLessEqual(c1["lo"], float(np.median(d)))
        self.assertGreaterEqual(c1["hi"], float(np.median(d)))


class TestPRCurve(unittest.TestCase):
    def test_perfect_ranking_has_unit_ap(self):
        scores = [0.9, 0.8, 0.1, 0.2]
        labels = [1, 1, 0, 0]
        self.assertAlmostEqual(stats.average_precision(scores, labels), 1.0)

    def test_worst_ranking_ap_matches_precision_of_positives(self):
        scores = [0.9, 0.8, 0.1, 0.2]
        labels = [0, 0, 1, 1]
        # positives land at ranks 3 and 4: AP = 0.5 * 1/3 + 0.5 * 1/2 = 5/12
        self.assertAlmostEqual(stats.average_precision(scores, labels), 5.0 / 12.0, places=9)

    def test_curve_starts_at_origin_and_ends_at_full_recall(self):
        c = stats.pr_curve([0.4, 0.6, 0.5], [0, 1, 0])
        self.assertEqual(c["recall"][0], 0.0)
        self.assertEqual(c["precision"][0], 1.0)
        self.assertAlmostEqual(c["recall"][-1], 1.0)
        self.assertEqual(c["n_pos"], 1)

    def test_no_positives_is_nan(self):
        self.assertTrue(np.isnan(stats.average_precision([0.1, 0.2], [0, 0])))

    def test_nan_scores_are_dropped(self):
        ap = stats.average_precision([0.9, np.nan, 0.1], [1, 1, 0])
        self.assertAlmostEqual(ap, 1.0)


if __name__ == "__main__":
    unittest.main()
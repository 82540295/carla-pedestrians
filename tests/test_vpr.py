"""Unit tests for bilm.vpr: sequence-level place-recognition protocols."""
import unittest

import numpy as np

from bilm import vpr


class TestArcAndCosine(unittest.TestCase):
    def test_arc_length(self):
        pts = np.array([[0.0, 0, 0], [3.0, 4, 0], [3.0, 4, 12.0]])
        np.testing.assert_allclose(vpr.arc_length(pts), [0.0, 5.0, 17.0])

    def test_cosine_matrix_range(self):
        rng = np.random.default_rng(0)
        emb = rng.standard_normal((10, 8)).astype(np.float32)
        S = vpr.cosine_matrix(emb)
        self.assertEqual(S.shape, (10, 10))
        self.assertLessEqual(float(np.abs(S).max()), 1.0 + 1e-5)


class TestRevisitRetrieval(unittest.TestCase):
    def _setup(self):
        # frames 1<->5 share place 0; frames 3<->7 share place 1
        emb = np.zeros((8, 4), dtype=np.float32)
        emb[0] = [0, 0, 1, 0]
        emb[1] = [1, 0, 0, 0]
        emb[2] = [0, 0, 0, 1]
        emb[3] = [0, 1, 0, 0]
        emb[4] = [0, 0, 0, 1]
        emb[5] = [1, 0.01, 0, 0]
        emb[6] = [0, 0, 1, 0]
        emb[7] = [0, 1, 0.01, 0]
        place_id = np.array([-1, 0, -1, 1, -1, 0, -1, 1])
        arc = np.arange(8, dtype=float) * 20.0  # 20 m between frames
        return emb, place_id, arc

    def test_recall_one_when_embeddings_match_places(self):
        emb, place_id, arc = self._setup()
        res = vpr.revisit_retrieval(emb, place_id, arc)
        self.assertEqual(res["n_queries"], 2)  # queries 5 and 7
        self.assertEqual(res["recall"][1], 1.0)
        self.assertEqual(res["recall"][5], 1.0)

    def test_miss_when_embedding_prefers_wrong_frame(self):
        emb, place_id, arc = self._setup()
        emb[5] = [0, 0, 0, 1]  # query 5 now looks like frame 4 (gallery, not its place)
        res = vpr.revisit_retrieval(emb, place_id, arc)
        self.assertEqual(res["n_queries"], 2)
        self.assertEqual(res["recall"][1], 0.5)


class TestTemporalRetrieval(unittest.TestCase):
    def test_loop_back_hits_its_own_past(self):
        # straight line 0..50 m then back to 5 m
        gt = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0], [30, 0, 0], [40, 0, 0],
                       [50, 0, 0], [5, 0, 0]], dtype=float)
        emb = np.eye(7, 4, dtype=np.float32)[:, :4]
        emb[6] = emb[0]  # frame 6 (at 5 m) looks like frame 0
        res = vpr.temporal_retrieval(emb, gt)
        self.assertGreaterEqual(res["n_queries"], 1)
        self.assertEqual(res["recall"][1], 1.0)


class TestEventLevelPR(unittest.TestCase):
    def test_out_and_back_loop(self):
        # out along x: frames 0..20 at 0..100 m; back: frames 21..40 at 95..0 m
        xs = np.concatenate([np.arange(21) * 5.0, (np.arange(20, -1, -1) * 5.0)])
        gt = np.column_stack([xs, np.zeros_like(xs), np.zeros_like(xs)])
        # position-coded embeddings: identical place -> identical direction on the unit circle
        theta = xs / 100.0 * np.pi
        emb = np.column_stack([np.cos(theta), np.sin(theta)]).astype(np.float32)
        res = vpr.event_level_pr(emb, gt, taus=(0.94,))
        row = res["table"][0]
        self.assertGreater(res["n_oracle"], 0)
        self.assertGreater(row["tp"], 0)
        self.assertAlmostEqual(row["precision"], 1.0)


if __name__ == "__main__":
    unittest.main()
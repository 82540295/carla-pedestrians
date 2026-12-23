"""Unit tests for bilm.seqio loader behaviour and bilm.manifest verification."""
import hashlib
import os
import tempfile
import unittest

import numpy as np

from bilm import manifest, seqio


class TestSeqIO(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name, text):
        with open(os.path.join(self.root, name), "w", encoding="utf-8") as fh:
            fh.write(text)

    def test_loaders_read_documented_columns(self):
        self._write(
            "ground_truth.txt",
            "timestamp,pos_x,pos_y,pos_z,roll,pitch,yaw\n0,1,2,3,0,0,0\n1,4,5,6,0,0,0\n",
        )
        self._write(
            "fusion_pose.txt",
            "timestamp,pos_x,pos_y,pos_z,yaw\n0,1,1,1,0\n1,2,2,2,0\n",
        )
        self._write(
            "visual_odometry.txt",
            "timestamp,vo_x,vo_y,vo_z,yaw\n0,7,8,9,0\n1,10,11,12,0\n",
        )
        gt = seqio.load_ground_truth(self.root)
        np.testing.assert_allclose(gt, [[1, 2, 3], [4, 5, 6]])
        ekf = seqio.load_fusion_pose(self.root)
        np.testing.assert_allclose(ekf, [[1, 1, 1], [2, 2, 2]])
        vo = seqio.load_visual_odometry(self.root)
        np.testing.assert_allclose(vo, [[7, 8, 9], [10, 11, 12]])
        self.assertEqual(seqio.load_trajectory(self.root, "EKF").shape, (2, 3))
        self.assertEqual(seqio.load_trajectory(self.root, "VO").shape, (2, 3))

    def test_missing_artifacts_return_none(self):
        self.assertIsNone(seqio.load_ground_truth(self.root))
        self.assertIsNone(seqio.load_trajectory(self.root, "NLM-loopline"))
        self.assertIsNone(seqio.load_mat_trajectory(os.path.join(self.root, "nope.mat")))

    def test_unknown_config_raises(self):
        with self.assertRaises(KeyError):
            seqio.load_trajectory(self.root, "EKF+scale")


class TestManifest(unittest.TestCase):
    def test_verify_manifest_ok_and_bad(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.txt")
            with open(path, "wb") as fh:
                fh.write(b"hello")
            digest = hashlib.sha256(b"hello").hexdigest()
            with open(os.path.join(tmp, "MANIFEST.sha256"), "w", encoding="utf-8") as fh:
                fh.write(f"{digest}  a.txt\n{'0' * 64}  b.txt\n")
            res = manifest.verify_manifest(tmp)
            self.assertEqual(res["ok"], 1)
            self.assertEqual(res["missing"], ["b.txt"])
            self.assertEqual(res["bad"], [])
            with open(path, "wb") as fh:
                fh.write(b"changed")
            res = manifest.verify_manifest(tmp)
            self.assertEqual(res["bad"], ["a.txt"])


if __name__ == "__main__":
    unittest.main()
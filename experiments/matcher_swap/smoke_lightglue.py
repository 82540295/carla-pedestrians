"""Smoke test: does LightGlue load from the local checkpoint and match a pair?

Cheap on purpose: one KITTI pair, count matches and time it. If this prints
sane numbers, LightGlue can replace SuperGlue as the second matcher in the
budget argument.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "third_party" / "SuperGluePretrainedNetwork-master"))
W = Path(r"D:\NLM_2026\weights\superpoint_lightglue.pth")
FR = Path(r"D:\bilm_tip\data\kitti_odom\dataset\sequences\00\image_0")


def load_lightglue():
    from kornia.feature import LightGlue
    m = LightGlue(features="superpoint", depth_confidence=-1, width_confidence=-1)
    sd = torch.load(W, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd) if isinstance(sd, dict) else sd
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print(f"load_state_dict: {len(missing)} missing, {len(unexpected)} unexpected")
    return m.eval()


def superpoint():
    from models.superpoint import SuperPoint
    sp = SuperPoint({"nms_radius": 4, "max_keypoints": 1024}).eval()
    return sp


def main():
    m = load_lightglue()
    sp = superpoint()
    a = cv2.imread(str(FR / "000000.png"), cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(str(FR / "000020.png"), cv2.IMREAD_GRAYSCALE)
    ta = torch.from_numpy(a / 255.0)[None, None].float()
    tb = torch.from_numpy(b / 255.0)[None, None].float()
    da, db = sp({"image": ta}), sp({"image": tb})
    k0 = da["keypoints"][0][None]
    k1 = db["keypoints"][0][None]
    d0 = da["descriptors"][0].T[None]
    d1 = db["descriptors"][0].T[None]
    t0 = time.time()
    out = m({"image0": {"image": ta, "keypoints": k0, "descriptors": d0},
             "image1": {"image": tb, "keypoints": k1, "descriptors": d1}})
    dt = time.time() - t0
    print("output keys:", list(out.keys()))
    for k, v in out.items():
        if torch.is_tensor(v):
            print(f"  {k}: shape {tuple(v.shape)}")
    mm = out.get("matches", torch.zeros(0, 2))
    mm = mm[0] if isinstance(mm, (list, tuple)) else mm
    n = mm.shape[0]
    print(f"matches {n}, {dt*1000:.0f} ms")


if __name__ == "__main__":
    main()
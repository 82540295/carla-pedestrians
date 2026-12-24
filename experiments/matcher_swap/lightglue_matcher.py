"""LightGlue behind the interface run_superglue_baseline expects.

The baseline calls matcher({"image0": .., "image1": ..}) and reads
keypoints0/keypoints1/matches0, where matches0 maps each keypoint of image 0 to
an index in image 1 or -1. kornia's LightGlue returns a match list instead, so
this module rebuilds the matches0 vector. Same SuperPoint detector, same 640 px
long side, same threshold-free scoring downstream: only the matcher changes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

SG_ROOT = Path(r"D:\bilm_tip\third_party\SuperGluePretrainedNetwork-master")
LG_WEIGHTS = Path(r"D:\NLM_2026\weights\superpoint_lightglue.pth")


class LightGlueMatching(nn.Module):
    def __init__(self, max_keypoints: int = 1024, weights: Path = LG_WEIGHTS):
        super().__init__()
        if str(SG_ROOT) not in sys.path:
            sys.path.insert(0, str(SG_ROOT))
        from models.superpoint import SuperPoint
        from kornia.feature import LightGlue

        self.sp = SuperPoint({"nms_radius": 4, "keypoint_threshold": 0.005,
                              "max_keypoints": max_keypoints}).eval()
        lg = LightGlue(features="superpoint", depth_confidence=-1, width_confidence=-1)
        sd = torch.load(weights, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd) if isinstance(sd, dict) else sd
        lg.load_state_dict(sd, strict=False)
        self.lg = lg.eval()

    def forward(self, data):
        a, b = data["image0"], data["image1"]
        da, db = self.sp({"image": a}), self.sp({"image": b})
        k0, k1 = da["keypoints"][0][None], db["keypoints"][0][None]
        d0, d1 = da["descriptors"][0].T[None], db["descriptors"][0].T[None]
        out = self.lg({"image0": {"image": a, "keypoints": k0, "descriptors": d0},
                       "image1": {"image": b, "keypoints": k1, "descriptors": d1}})
        m = out["matches"]
        m = m[0] if isinstance(m, (list, tuple)) else m

        n0 = k0.shape[1]
        matches0 = torch.full((1, n0), -1, dtype=torch.long, device=m.device)
        if m.numel():
            matches0[0, m[:, 0].long()] = m[:, 1].long()
        return {"keypoints0": k0, "keypoints1": k1, "matches0": matches0,
                "matching_scores0": torch.ones_like(matches0, dtype=torch.float)}
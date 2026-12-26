"""Trace one real loop pair, printing every intermediate.

Geometry is already proven on synthetic scenes, so the fault has to be in how this
pipeline hands matches, triangulated points and PnP their arguments. This prints
the counts and the three candidate magnitudes side by side so the broken link is
visible instead of inferred.

Usage: python experiments/loop_closure/trace_one_pair.py --qi 0 --cj 891
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "vo"))
from geometry import project, triangulate_pair  # noqa: E402
from run_measured_posegraph import load_poses  # noqa: E402
from run_stereo_vo import K, build, read_pair  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--qi", type=int, default=0)
    ap.add_argument("--cj", type=int, default=891)
    ap.add_argument("--poses", default=r"D:\bilm_tip\logs\vo_stereo_00.txt")
    ap.add_argument("--dataset", default=r"D:\bilm_tip\data\kitti_odom\dataset")
    args = ap.parse_args()

    root = Path(args.dataset)
    poses = load_poses(args.poses)
    m = build("cuda")
    cache = {}

    def feats(i):
        if i not in cache:
            a, _ = read_pair(root, args.seq, i)
            with torch.no_grad():
                inp = torch.from_numpy(a.astype(np.float32) / 255.0)[None, None].cuda()
                f = m.superpoint({"image": inp})
            cache[i] = (f["keypoints"][0][:, :2].cpu().numpy(),
                        f["descriptors"][0].cpu(), f["scores"][0].cpu())
        return cache[i]

    def match(i, j):
        k0, d0, s0 = feats(i)
        k1, d1, s1 = feats(j)
        img = torch.from_numpy(read_pair(root, args.seq, i)[0].astype(np.float32) / 255.0)[None, None].cuda()
        data = {"keypoints0": torch.from_numpy(k0[None].astype(np.float32)).cuda(),
                "keypoints1": torch.from_numpy(k1[None].astype(np.float32)).cuda(),
                "descriptors0": d0[None].cuda(), "descriptors1": d1[None].cuda(),
                "scores0": s0[None].cuda(), "scores1": s1[None].cuda(),
                "image0": img, "image1": img}
        sg = m.superglue(data)
        idx = sg["matches0"][0].cpu().numpy()
        sel = idx > -1
        return np.flatnonzero(sel), idx[sel], k0, k1

    qi, cj = args.qi, args.cj
    kq = feats(qi)[0]
    Xw, qidx = [], []
    for b in (2, 4):
        s0, s1, k0, k1 = match(qi, qi + b)
        X, keep = triangulate_pair(K, poses[qi], poses[qi + b], k0[s0], k1[s1])
        print(f"base {b}: matches {len(s0)} kept {int(keep.sum())}")
        Xw.append(X)
        qidx.append(s0[keep])
    Xw = np.concatenate(Xw)
    qidx = np.concatenate(qidx)
    print(f"map points {len(Xw)}  qi keypoints {len(kq)}")

    s0, s1, _, kcj = match(qi, cj)
    print(f"qi-cj matches {len(s0)}")
    lut = {int(a): int(b) for a, b in zip(s0, s1)}
    mask = np.isin(qidx, s0)
    obj = Xw[mask]
    rows = [lut[int(q)] for q in qidx[mask]]
    img = kcj[rows]
    print(f"obj rows {len(obj)}  img rows {len(img)}  lut {len(lut)}")
    print(f"mean img point {img.mean(0).round(1)}  mean qi kp {kq.mean(0).round(1)}")
    print(f"mean |img - qi kp of same index| "
          f"{np.abs(img - kq[s0[:len(img)]]).mean():.2f} px")

    ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img.astype(np.float64), K, None,
                                             flags=cv2.SOLVEPNP_ITERATIVE,
                                             reprojectionError=3.0, iterationsCount=500,
                                             confidence=0.999)
    R, _ = cv2.Rodrigues(rvec)
    C = -R.T @ tvec.ravel()
    print(f"inliers {0 if inl is None else len(inl)}  |tvec| {np.linalg.norm(tvec):.2f}")
    print(f"|C - p_qi| {np.linalg.norm(C - poses[qi][:3, 3]):.2f}")
    print(f"|truth|    {np.linalg.norm(poses[cj][:3, 3] - poses[qi][:3, 3]):.2f}")
    print(f"|C - p_cj| {np.linalg.norm(C - poses[cj][:3, 3]):.2f}")
    err = np.linalg.norm(np.array([project(K, np.vstack([R, [0, 0, 0, 1]]), p[None])[0]
                                   for p in obj]) - img, axis=1)
    print(f"reprojection median {np.median(err):.2f} px")


if __name__ == "__main__":
    main()
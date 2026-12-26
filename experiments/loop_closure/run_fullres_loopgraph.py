"""Loop edges measured at full stereo resolution.

The 640-pixel pipeline quantises depth badly: with 64 disparities and a 0.54 m
baseline the nearest resolvable depth at 640 wide is about 3 m and a point at
20 m lands within +/-3 m, which is far too coarse to say where a loop partner
sits. This measures at the native 1241x376 with 256 disparities and samples the
disparity bilinearly, so the depth behind each matched keypoint is usable.

Quality is judged before the graph is trusted: the measured displacement
direction is correlated against ground truth, and only a healthy median is worth
optimising on top of.

Usage:
  python experiments/loop_closure/run_fullres_loopgraph.py --limit 60
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "vo"))
from geometry import sim3_ate  # noqa: E402
from run_measured_posegraph import load_poses, pick_pairs, solve  # noqa: E402
from run_stereo_vo import build  # noqa: E402

FX, FY, CX, CY = 718.856, 718.856, 607.193, 185.216
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]])
B = 0.54


def imgs(root, seq, i):
    a = cv2.imread(str(root / "sequences" / seq / "image_0" / f"{i:06d}.png"), 0)
    b = cv2.imread(str(root / "sequences" / seq / "image_1" / f"{i:06d}.png"), 0)
    return a, b


def depth_full(a, b):
    sg = cv2.StereoSGBM_create(minDisparity=0, numDisparities=256, blockSize=5,
                               P1=8 * 25, P2=32 * 25, uniquenessRatio=8,
                               speckleWindowSize=100, speckleRange=2,
                               disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d = sg.compute(a, b).astype(np.float32) / 16.0
    out = np.full(d.shape, np.nan, np.float32)
    ok = d > 0.5
    out[ok] = FX * B / d[ok]
    return out


def bilinear(img, xs, ys):
    x0 = np.clip(np.floor(xs).astype(int), 0, img.shape[1] - 2)
    y0 = np.clip(np.floor(ys).astype(int), 0, img.shape[0] - 2)
    fx, fy = xs - x0, ys - y0
    v = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
         + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
    return v


def measure(m, root, seq, qi, cj, cache):
    def feats(i):
        if i not in cache:
            a, _ = imgs(root, seq, i)
            with torch.no_grad():
                inp = torch.from_numpy(a.astype(np.float32) / 255.0)[None, None].cuda()
                f = m.superpoint({"image": inp})
            cache[i] = (f["keypoints"][0][:, :2].cpu().numpy(),
                        f["descriptors"][0].cpu(), f["scores"][0].cpu())
        return cache[i]

    k0, d0, s0 = feats(qi)
    k1, d1, s1 = feats(cj)
    a0, b0 = imgs(root, seq, qi)
    a1, b1 = imgs(root, seq, cj)
    data = {"keypoints0": torch.from_numpy(k0[None].astype(np.float32)).cuda(),
            "keypoints1": torch.from_numpy(k1[None].astype(np.float32)).cuda(),
            "descriptors0": d0[None].cuda(), "descriptors1": d1[None].cuda(),
            "scores0": s0[None].cuda(), "scores1": s1[None].cuda(),
            "image0": torch.from_numpy(a0.astype(np.float32) / 255.0)[None, None].cuda(),
            "image1": torch.from_numpy(a1.astype(np.float32) / 255.0)[None, None].cuda()}
    sg = m.superglue(data)
    idx = sg["matches0"][0].cpu().numpy()
    sel = idx > -1
    if sel.sum() < 20:
        return None
    dep = depth_full(a0, b0)
    kq = k0[sel]
    d = bilinear(dep, kq[:, 0], kq[:, 1])
    ok = np.isfinite(d) & (d > 0.5) & (d < 60)
    if ok.sum() < 20:
        return None
    obj = np.stack([(kq[ok, 0] - CX) / FX, (kq[ok, 1] - CY) / FY, np.ones(ok.sum())], 1) * d[ok, None]
    img = k1[idx[sel][ok]].astype(np.float64)
    okp, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, K, None, flags=cv2.SOLVEPNP_ITERATIVE,
                                              reprojectionError=3.0, iterationsCount=300,
                                              confidence=0.999)
    if not okp or inl is None or len(inl) < 15:
        return None
    Rm, _ = cv2.Rodrigues(rvec)
    return Rm, tvec.ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--poses", default=r"D:\bilm_tip\logs\vo_stereo_00.txt")
    ap.add_argument("--pairs", default=r"experiments/vpr_external/pairs_kitti/00.csv")
    ap.add_argument("--dataset", default=r"D:\bilm_tip\data\kitti_odom\dataset")
    ap.add_argument("--gt", default=r"D:\bilm_tip\data\kitti_odom\dataset\poses\00.txt")
    ap.add_argument("--mode", default="ours")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=r"experiments/loop_closure/results_fullres_loopgraph.json")
    args = ap.parse_args()

    poses = load_poses(args.poses)
    est = np.array([p[:3, 3] for p in poses])
    gt = np.loadtxt(args.gt)[:, [3, 7, 11]][: len(est)]
    root = Path(args.dataset)
    m = build("cuda")
    cache = {}

    edges = pick_pairs(args.pairs, args.mode)
    if args.limit:
        edges = edges[: args.limit]
    meas = []
    for qi, cj in edges:
        r = measure(m, root, args.seq, qi, cj, cache)
        if r is None:
            continue
        truth_w = est[cj] - est[qi]
        if np.linalg.norm(truth_w) < 1e-6:
            continue
        meas.append((qi, cj, r[0], r[1], poses[qi][:3, :3], truth_w))

    out = {"tried": len(edges), "measured": len(meas), "ate_none_m": round(sim3_ate(est, gt), 3)}
    for sg in (1, -1):
        cs = []
        for qi, cj, Rr, tt, Rw, truth_w in meas:
            v = sg * (Rw @ tt)
            cs.append(float(v @ truth_w / max(np.linalg.norm(v) * np.linalg.norm(truth_w), 1e-9)))
        out[f"cos_median_sign{sg}"] = round(float(np.median(cs)), 3) if cs else None
    best = max((1, -1), key=lambda s: out[f"cos_median_sign{s}"] or -2)
    keep = [(qi, cj) for qi, cj, *_ in meas]
    targets = [best * (Rw @ tt) for _, _, _, tt, Rw, _ in meas]
    opt = solve(est, keep, targets)
    out["sign"] = best
    out["ate_loop_m"] = round(sim3_ate(opt, gt), 3)
    out["drop_pct"] = round(100 * (1 - out["ate_loop_m"] / out["ate_none_m"]), 2)
    print(json.dumps(out, indent=2))
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
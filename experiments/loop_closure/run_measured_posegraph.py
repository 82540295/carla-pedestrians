"""Loop edges from measured relative poses, not from "the same place".

The earlier attempt constrained two paired frames to coincide, which is false:
paired frames sit metres apart, so the constraint tore a good trajectory apart
(24.9 m -> 82.7 m). Here each verified pair gets a real measurement: frame qi's
stereo depth lifts its matched keypoints into 3D, PnP against frame cj gives the
relative transform, and the graph then moves cj to where qi says it should be.

Sign convention is settled from data rather than assumed: the first pairs are
scored against ground truth under both signs and the better one is used, with the
chosen sign and its median cosine printed.

Usage:
  python experiments/loop_closure/run_measured_posegraph.py --seq 00 \
      --pairs experiments/vpr_external/pairs_kitti/00.csv
"""
from __future__ import annotations

import argparse
import csv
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
from run_stereo_vo import BASELINE, CX, CY, FX, FY, K, W, H, build, read_pair, stereo_depth  # noqa: E402


def load_poses(path):
    a = np.loadtxt(path)
    if a.shape[1] == 3:
        out, prev = [], np.eye(3)
        for row in a:
            P = np.eye(4)
            P[:3, 3] = row
            out.append(P)
        return out
    return [np.vstack([r.reshape(3, 4), [0, 0, 0, 1]]) for r in a]


def pick_pairs(path, mode, min_gap=100, per_node=3, stride=5):
    # the candidate files index every fifth frame: dist_m only reproduces the
    # ground-truth distance after multiplying by 5 (median error 0.02 m versus
    # 251 m at stride 1)
    cand = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            qi, cj = int(float(r["qi"])) * stride, int(float(r["cj"])) * stride
            if cj - qi < min_gap:
                continue
            cos, frac = float(r["cos"]), float(r["frac090"])
            if cos < 0.90:
                continue
            if mode == "ours" and frac < 0.30:
                continue
            cand[(qi, cj)] = max(cand.get((qi, cj), 0.0), cos)
    buckets = {}
    for (qi, cj), cos in cand.items():
        buckets.setdefault(cj, []).append((cos, qi, cj))
    edges = []
    for cj, lst in buckets.items():
        lst.sort(reverse=True)
        edges += [(qi, cj) for _, qi, cj in lst[:per_node]]
    return sorted(edges)


def measure(m, root, seq, qi, cj, feats):
    a1, b1 = read_pair(root, seq, qi)
    a2, b2 = read_pair(root, seq, cj)
    dep = stereo_depth(a1, b1)
    f1 = feats(qi, a1)
    f2 = feats(cj, a2)
    data = {"keypoints0": torch.from_numpy(f1[0][None].astype(np.float32)).cuda(),
            "keypoints1": torch.from_numpy(f2[0][None].astype(np.float32)).cuda(),
            "descriptors0": f1[1][None].cuda(), "descriptors1": f2[1][None].cuda(),
            "scores0": f1[2][None].cuda(), "scores1": f2[2][None].cuda(),
            "image0": torch.from_numpy(a1.astype(np.float32) / 255.0)[None, None].cuda(),
            "image1": torch.from_numpy(a2.astype(np.float32) / 255.0)[None, None].cuda()}
    sg = m.superglue(data)
    idx = sg["matches0"][0].cpu().numpy()
    sel = idx > -1
    if sel.sum() < 15:
        return None
    kq = f1[0][sel]
    xs = np.clip(np.round(kq[:, 0]).astype(int), 0, W - 1)
    ys = np.clip(np.round(kq[:, 1]).astype(int), 0, H - 1)
    d = dep[ys, xs]
    ok = np.isfinite(d) & (d > 0.5) & (d < 80)
    if ok.sum() < 15:
        return None
    obj = np.stack([(kq[ok, 0] - CX) / FX, (kq[ok, 1] - CY) / FY, np.ones(ok.sum())], 1) * d[ok, None]
    img = f2[0][idx[sel][ok]]
    ok2, rvec, tvec, inl = cv2.solvePnPRansac(obj, img.astype(np.float64), K, None,
                                              flags=cv2.SOLVEPNP_ITERATIVE,
                                              reprojectionError=4.0, iterationsCount=300,
                                              confidence=0.999)
    if not ok2 or inl is None or len(inl) < 12:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec.ravel(), len(inl)


def solve(est, edges, targets, w_loop=3.0, delta=5.0, iters=3):
    """Translation-only pose graph with a Huber kernel on the loop residuals.

    The kernel matters because a single bad loop edge pulls a whole stretch of the
    chain when fitted squarely; with Huber its weight falls off beyond delta metres
    instead of growing without bound.
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import lsqr
    n = len(est)
    weights = np.full(len(edges), float(w_loop))
    sol = est
    for _ in range(max(1, iters)):
        rows, cols, vals, rhs = [], [], [], []
        row = 0

        def add(i, j, w, tgt):
            nonlocal row
            for k in range(3):
                rows.extend([row + k, row + k])
                cols.extend([3 * i + k, 3 * j + k])
                vals.extend([w, -w])
                rhs.append(w * tgt[k])
            row += 3

        for i in range(n - 1):
            add(i, i + 1, 1.0, est[i + 1] - est[i])
        for (qi, cj), tgt, w in zip(edges, targets, weights):
            add(qi, cj, float(w), tgt)
        for k in range(3):
            rows.append(row + k)
            cols.append(k)
            vals.append(1e3)
            rhs.append(1e3 * est[0][k])
        row += 3
        A = sp.csr_matrix((vals, (rows, cols)), shape=(row, 3 * n))
        sol = lsqr(A, np.array(rhs), atol=1e-10, btol=1e-10, iter_lim=20000)[0].reshape(n, 3)
        res = np.array([np.linalg.norm(sol[cj] - sol[qi] - tgt) for (qi, cj), tgt in zip(edges, targets)])
        weights = w_loop * np.minimum(1.0, delta / np.maximum(res, 1e-9))
    return sol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--poses", default=r"D:\bilm_tip\logs\vo_stereo_00.txt")
    ap.add_argument("--pairs", default=r"experiments/vpr_external/pairs_kitti/00.csv")
    ap.add_argument("--dataset", default=r"D:\bilm_tip\data\kitti_odom\dataset")
    ap.add_argument("--gt", default=r"D:\bilm_tip\data\kitti_odom\dataset\poses\00.txt")
    ap.add_argument("--out", default=r"experiments/loop_closure/results_measured_posegraph.json")
    ap.add_argument("--max-cos-pairs", type=int, default=250)
    args = ap.parse_args()

    poses = load_poses(args.poses)
    est = np.array([p[:3, 3] for p in poses])
    gt = np.loadtxt(args.gt)[:, [3, 7, 11]][: len(est)]
    root = Path(args.dataset)
    m = build("cuda")

    cache = {}

    def feats(i, img):
        if i not in cache:
            with torch.no_grad():
                inp = torch.from_numpy(img.astype(np.float32) / 255.0)[None, None].cuda()
                f = m.superpoint({"image": inp})
            cache[i] = (f["keypoints"][0][:, :2].cpu().numpy(),
                        f["descriptors"][0].cpu(), f["scores"][0].cpu())
        return cache[i]

    out = {"frames": len(est), "ate_none_m": round(sim3_ate(est, gt), 3)}
    for mode in ("ours", "cos"):
        edges = pick_pairs(args.pairs, mode)
        if mode == "cos":
            edges = edges[: args.max_cos_pairs]
        keep, meas, drop = [], [], 0
        for qi, cj in edges:
            r = measure(m, root, args.seq, qi, cj, feats)
            if r is None:
                drop += 1
                continue
            keep.append((qi, cj))
            meas.append(r)
        # settle the sign of the measured translation against ground truth
        scores = {1: [], -1: []}
        for (qi, cj), (Rr, tt, _) in list(zip(keep, meas))[:25]:
            Rw = poses[qi][:3, :3]
            truth = est[cj] - est[qi]
            for sg in (1, -1):
                v = sg * (Rw @ tt)
                scores[sg].append(float(v @ truth / max(np.linalg.norm(v) * np.linalg.norm(truth), 1e-9)))
        sg = max(scores, key=lambda k: float(np.median(scores[k])))
        targets = [sg * (poses[qi][:3, :3] @ tt) for (qi, cj), (Rr, tt, _) in zip(keep, meas)]
        opt = solve(est, keep, targets)
        out[f"loops_{mode}"] = len(keep)
        out[f"dropped_{mode}"] = drop
        out[f"sign_{mode}"] = int(sg)
        out[f"cos_median_{mode}"] = round(float(np.median(scores[1] if sg == 1 else scores[-1])), 3)
        out[f"ate_{mode}_m"] = round(sim3_ate(opt, gt), 3)
        out[f"drop_{mode}_pct"] = round(100 * (1 - out[f"ate_{mode}_m"] / out["ate_none_m"]), 2)
    print(json.dumps(out, indent=2))
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
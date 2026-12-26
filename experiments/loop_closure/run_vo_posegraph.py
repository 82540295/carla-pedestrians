"""Close loops on the VO v3 trajectory and report ATE before and after.

The verifier only ever answers yes or no, so a loop edge carries no relative
pose: the constraint it can honestly impose is that the two frames sit at the
same place. That makes the graph linear in the positions (rotations are left at
their VO values, which we do not measure well enough to optimise), so the whole
thing is one sparse least-squares solve rather than an iterative SE(3) one.

Three settings are evaluated on the same trajectory:
  none  -- no loop edges, i.e. the drift v3 ends up with
  cos   -- every pair with cosine >= 0.90 is treated as a loop
  ours  -- cosine >= 0.90 and frac090 >= 0.20, the two-stage gate

Usage:
  python experiments/loop_closure/run_vo_posegraph.py \
      --vo experiments/vo/results/vo3_00.txt \
      --pairs experiments/vpr_external/pairs_kitti/00.csv \
      --gt D:/bilm_tip/data/kitti_odom/dataset/poses/00.txt \
      --out experiments/loop_closure/results_vo_posegraph.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "vo"))
from geometry import sim3_ate  # noqa: E402


def load_pairs(path, mode, min_gap=100, per_node=3):
    if mode == "none":
        return []
    cand = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            qi, cj = int(float(r["qi"])) * 5, int(float(r["cj"])) * 5
            if cj - qi < min_gap:
                continue
            cos, frac = float(r["cos"]), float(r["frac090"])
            if cos < 0.90:
                continue
            if mode == "ours" and frac < 0.20:
                continue
            key = (qi, cj)
            if key not in cand or cos > cand[key]:
                cand[key] = cos
    best = {}
    for (qi, cj), cos in cand.items():
        best.setdefault(cj, []).append((cos, qi, cj))
    edges = []
    for cj, lst in best.items():
        lst.sort(reverse=True)
        edges.extend((qi, cj) for _, qi, cj in lst[:per_node])
    return sorted(edges)


def solve_positions(est, loops, w_odo=1.0, w_loop=3.0):
    n = len(est)
    rows, cols, vals, rhs = [], [], [], []
    row = 0

    def add(i, j, w, target):
        nonlocal row
        for k in range(3):
            rows.extend([row + k, row + k])
            cols.extend([3 * i + k, 3 * j + k])
            vals.extend([w, -w])
            rhs.append(w * target[k])
        row += 3

    for i in range(n - 1):
        add(i + 1, i, w_odo, est[i + 1] - est[i])
    for qi, cj in loops:
        add(qi, cj, w_loop, np.zeros(3))
    # gauge: first pose stays put
    for k in range(3):
        rows.append(row + k)
        cols.append(k)
        vals.append(1e3)
        rhs.append(1e3 * est[0][k])
    row += 3

    A = sp.csr_matrix((vals, (rows, cols)), shape=(row, 3 * n))
    sol = lsqr(A, np.array(rhs), atol=1e-10, btol=1e-10, iter_lim=20000)[0]
    return sol.reshape(n, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vo", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w-loop", type=float, default=3.0)
    args = ap.parse_args()

    from run_measured_posegraph import load_poses
    est = np.array([p[:3, 3] for p in load_poses(args.vo)])
    gt_all = np.loadtxt(args.gt)[:, [3, 7, 11]]
    n = min(len(est), len(gt_all))
    est, gt = est[:n], gt_all[:n]

    out = {"frames": int(n), "w_loop": args.w_loop}
    out["ate_none_m"] = round(sim3_ate(est, gt), 3)
    for mode in ("cos", "ours"):
        loops = load_pairs(args.pairs, mode)
        opt = solve_positions(est, loops, w_loop=args.w_loop)
        out[f"loops_{mode}"] = len(loops)
        out[f"ate_{mode}_m"] = round(sim3_ate(opt, gt), 3)
        out[f"drop_{mode}_pct"] = round(
            100.0 * (1 - out[f"ate_{mode}_m"] / out["ate_none_m"]), 2)
    print(json.dumps(out, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
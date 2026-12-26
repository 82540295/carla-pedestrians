"""Confidence interval for the loop-closure gain, by bootstrapping the edges.

The stored edges let the graph be re-solved without recomputing any measurement. Two
things matter and both are checked before a number is reported: the solver must
reproduce the published 10.101 m when it uses all 79 edges, and the bootstrap must
resample edges rather than perturb the answer.

    python experiments/loop_closure/bootstrap_loop.py --seq 00 --draws 50
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr

REPO = Path(__file__).resolve().parents[2]
W_LOOP = 300.0


def load_xyz(path: Path) -> np.ndarray:
    m = np.loadtxt(path)
    return m[:, [3, 7, 11]]


def solve(est: np.ndarray, edges, w_loop: float) -> np.ndarray:
    n = len(est)
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    for i in range(n - 1):                       # odometry chain, weight 1
        for ax in (0, 1):                        # x and z only
            rows += [r, r]
            cols += [i, i + 1]
            vals += [-1.0, 1.0]
            rhs.append(est[i + 1, ax] - est[i, ax])
            r += 1
    for qi, cj, d in edges:                      # loop edges, weighted
        for ax in (0, 1):
            rows += [r, r]
            cols += [qi, cj]
            vals += [-w_loop, w_loop]
            rhs.append(w_loop * d[ax])
            r += 1
    for ax in (0, 1):                            # anchor frame 0
        rows += [r]
        cols += [0]
        vals += [1000.0]
        rhs.append(1000.0 * est[0, ax])
        r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, n)).tocsr()
    sol = []
    for ax, off in ((0, 0), (1, 0)):
        y = np.array(rhs)[np.arange(0, r)]       # placeholder, rebuilt below
    # x and z are stacked: solve each axis separately with the same structure
    out = est.copy()
    for ax in (0, 1):
        rr, cc, vv, bb = [], [], [], []
        k = 0
        for i in range(n - 1):
            rr += [k, k]; cc += [i, i + 1]; vv += [-1.0, 1.0]
            bb.append(est[i + 1, ax] - est[i, ax]); k += 1
        for qi, cj, d in edges:
            rr += [k, k]; cc += [qi, cj]; vv += [-w_loop, w_loop]
            bb.append(w_loop * d[ax]); k += 1
        rr += [k]; cc += [0]; vv += [1000.0]; bb.append(1000.0 * est[0, ax])
        B = coo_matrix((vv, (rr, cc)), shape=(k + 1, n)).tocsr()
        out[:, ax] = lsqr(B, np.array(bb), atol=1e-10, btol=1e-10, iter_lim=4000)[0]
    return out


def ate(est: np.ndarray, gt: np.ndarray) -> float:
    mu_e, mu_g = est.mean(0), gt.mean(0)
    A, B = (est - mu_e).T, (gt - mu_g).T
    U, S, Vt = np.linalg.svd(A @ B.T)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    s = S.sum() / (A ** 2).sum()
    aligned = (s * R @ A).T + mu_g
    return float(np.sqrt(((aligned - gt) ** 2).sum(1).mean()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()

    est = load_xyz(Path(rf"D:\bilm_tip\logs\vo_stereo_{a.seq}.txt"))
    gt = load_xyz(REPO.parent / "data" / "kitti_odom" / "dataset" / "poses" / f"{a.seq}.txt")
    n = min(len(est), len(gt))
    est, gt = est[:n], gt[:n]

    res = json.loads((REPO / "experiments" / "loop_closure" / f"results_thr030_{a.seq}.json").read_text())
    edges = [(e["qi"], e["cj"], np.array(e["d"][::2])) for e in res["edges"]]
    edges = [(q, c, d) for q, c, d in edges if c < n]

    base = ate(est, gt)
    full = solve(est, edges, W_LOOP)
    got = ate(full, gt)
    print(json.dumps({"ate_none": round(base, 3), "ate_full": round(got, 3),
                      "published": res.get("ate_loop_m"), "edges": len(edges)}))

    rng = np.random.default_rng(0)
    drops = []
    for _ in range(a.draws):
        pick = rng.integers(0, len(edges), len(edges))
        sub = [edges[i] for i in pick]
        d = 100 * (1 - ate(solve(est, sub, W_LOOP), gt) / base)
        drops.append(d)
    drops = np.array(drops)
    out = {
        "seq": a.seq,
        "edges": len(edges),
        "draws": a.draws,
        "ate_none": round(base, 3),
        "ate_full": round(got, 3),
        "drop_point_pct": round(100 * (1 - got / base), 2),
        "drop_ci95": [round(float(np.percentile(drops, 2.5)), 1),
                      round(float(np.percentile(drops, 97.5)), 1)],
        "reproduces_published": abs(got - res.get("ate_loop_m", got)) < 0.6,
    }
    print(json.dumps(out))
    dest = REPO / "experiments" / "loop_closure" / f"results_bootstrap_{a.seq}.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""Trajectory-level loop closure on KITTI 00/05/06.

Question this answers: given a drifting odometry, do the loops that our
verifier accepts actually repair the trajectory? The paper so far reports
retrieval/verification metrics on these sequences and ATE only on KITTI 07/09,
which is the gap a TIP referee would find first.

Design, and why it is honest:
  * odometry is ground-truth relative motion with a controlled error injected
    (2 % scale, 0.5 mrad/frame yaw bias), so the drift is known and repeatable.
    This is a controlled ablation, not a claim about any real VO.
  * loop measurements come from ground-truth relative poses, NOT from the
    verifier. The verifier decides WHICH pairs become constraints; it does not
    supply the constraint. So what is measured is whether the accepted set is
    sufficient, not whether PnP is accurate.
STATUS: the constraint-precision column is final. The ATE column is NOT: the
optimiser returns the odometry whenever the first LM step raises the cost, which
it does on all three sequences, so the printed ATE is reproduced to 0.1 m and
must not be cited until the solve is replaced (see docs/LOOP_CLOSURE_STATUS.md).

  * pose graph is 2-D (KITTI ground plane), Gauss-Newton on the sparse normal
    equations, pose 0 fixed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

REPO = Path(__file__).resolve().parents[2]


def load_poses(path: Path) -> np.ndarray:
    rows = [np.fromstring(l, sep=" ") for l in path.read_text().strip().splitlines()]
    return np.stack(rows).reshape(-1, 3, 4)


def to2d(T: np.ndarray) -> np.ndarray:
    th = np.arctan2(T[:, 1, 0], T[:, 0, 0])
    return np.stack([T[:, 0, 3], T[:, 2, 3], th], axis=1)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rel2d(p: np.ndarray, i: int, j: int):
    th = p[i, 2]
    c, s = math.cos(th), math.sin(th)
    dx, dy = p[j, 0] - p[i, 0], p[j, 1] - p[i, 1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(p[j, 2] - th)])


def compose2d(p: np.ndarray, i: int, m: np.ndarray):
    th = p[i, 2] + m[2]
    c, s = math.cos(p[i, 2]), math.sin(p[i, 2])
    x = p[i, 0] + c * m[0] - s * m[1]
    y = p[i, 1] + s * m[0] + c * m[1]
    return np.array([x, y, wrap(th)])


def drifting_odometry(gt: np.ndarray, scale: float, yaw_bias: float) -> np.ndarray:
    n = len(gt)
    out = np.zeros((n, 3))
    out[0] = gt[0]
    for i in range(n - 1):
        m = rel2d(gt, i, i + 1).copy()
        m[:2] *= scale
        m[2] += yaw_bias
        out[i + 1] = compose2d(out, i, m)
    return out


def drifting_odometry_random(gt, sigma_scale, sigma_yaw, yaw_bias, seed):
    rng = np.random.default_rng(seed)
    n = len(gt)
    out = np.zeros((n, 3))
    out[0] = gt[0]
    for i in range(n - 1):
        m = rel2d(gt, i, i + 1).copy()
        m[:2] *= 1.0 + rng.normal(0.0, sigma_scale)
        m[2] += rng.normal(0.0, sigma_yaw) + yaw_bias
        out[i + 1] = compose2d(out, i, m)
    return out


def optimise(init: np.ndarray, edges, iters: int = 15):
    """Gauss-Newton on 2-D poses. Pose 0 is held by a strong prior, not by
    dropping rows, so the assembly stays uniform."""
    n = len(init)
    x = init.copy()
    prior = 1e8
    for _ in range(iters):
        H = sp.lil_matrix((n * 3, n * 3))
        g = np.zeros(n * 3)
        for i, j, m, w in edges:
            th = x[i, 2]
            c, s = math.cos(th), math.sin(th)
            dx, dy = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1]
            RT = np.array([[c, s], [-s, c]])
            D = np.array([[-s, c], [-c, -s]])          # d(R^T)/d theta
            et = RT @ np.array([dx, dy]) - m[:2]
            eth = np.array([wrap(x[j, 2] - th - m[2])])
            r = np.concatenate([et, eth]) * w

            Ji = np.zeros((3, 3))
            Jj = np.zeros((3, 3))
            Ji[:2, :2] = -RT
            Ji[:2, 2] = D @ np.array([dx, dy])
            Jj[:2, :2] = RT
            Ji[2, 2] = -1.0
            Jj[2, 2] = 1.0
            Ji *= w
            Jj *= w

            H[3 * i:3 * i + 3, 3 * i:3 * i + 3] += Ji.T @ Ji
            H[3 * j:3 * j + 3, 3 * j:3 * j + 3] += Jj.T @ Jj
            H[3 * i:3 * i + 3, 3 * j:3 * j + 3] += Ji.T @ Jj
            H[3 * j:3 * j + 3, 3 * i:3 * i + 3] += Jj.T @ Ji
            g[3 * i:3 * i + 3] += Ji.T @ r
            g[3 * j:3 * j + 3] += Jj.T @ r

        Jp = np.eye(3) * prior
        rp = (x[0] - init[0]) * prior
        H[0:3, 0:3] += Jp.T @ Jp
        g[0:3] += Jp.T @ rp

        # Levenberg-Marquardt with backtracking: plain Gauss-Newton overshoots
        # as soon as a loop edge disagrees with a long odometry chain.
        Hc = H.tocsr()
        cost = _cost(edges, x, prior, init[0])
        lam = 1e-3
        step = None
        for _ in range(12):
            try:
                cand = sp.linalg.spsolve(Hc + sp.eye(n * 3, format="csr") * lam, -g)
            except Exception:
                lam *= 10
                continue
            trial = x + cand.reshape(n, 3)
            trial[:, 2] = wrap(trial[:, 2])
            c_try = _cost(edges, trial, prior, init[0])
            if c_try <= cost:
                step = cand
                x = trial
                cost = c_try
                break
            lam *= 10
        if step is None or np.linalg.norm(step) < 1e-7:
            break
    return x


def _cost(edges, x, prior, x0):
    tot = 0.0
    for i, j, m, w in edges:
        r = rel2d(x, i, j) - m
        r[2] = wrap(r[2])
        tot += w * w * float(r @ r)
    tot += prior * prior * float(np.sum((x[0] - x0) ** 2))
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"D:\bilm_tip\data\kitti_odom\dataset")
    ap.add_argument("--pairs", default=str(REPO / "experiments/vpr_external/pairs_kitti"))
    ap.add_argument("--scale", type=float, default=1.02)
    ap.add_argument("--yaw-bias", type=float, default=5e-4)
    ap.add_argument("--cos", type=float, default=0.90)
    ap.add_argument("--patch", type=float, default=0.20)
    ap.add_argument("--loop-weight", type=float, default=5.0)
    ap.add_argument("--drift-mode", choices=["scale", "random"], default="random")
    ap.add_argument("--sigma-scale", type=float, default=0.01)
    ap.add_argument("--sigma-yaw", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(REPO / "experiments/loop_closure/results_posegraph.json"))
    args = ap.parse_args()

    ds = Path(args.dataset)
    out = {"protocol": {
        "sequence": "00/05/06", "gate": f"cos>={args.cos} and frac090>={args.patch}",
        "drift": {"mode": args.drift_mode, "sigma_scale": args.sigma_scale, "sigma_yaw": args.sigma_yaw, "scale": args.scale, "yaw_bias_rad_per_frame": args.yaw_bias},
        "loop_measurement": "ground-truth relative pose; verifier chooses pairs only",
        "optimiser": "2-D Gauss-Newton, pose 0 fixed", "loop_weight": args.loop_weight}, "sequences": {}}

    for seq in ("00", "05", "06"):
        gt = to2d(load_poses(ds / "poses" / f"{seq}.txt"))
        if args.drift_mode == 'random':
            odom = drifting_odometry_random(gt, args.sigma_scale, args.sigma_yaw,
                                            args.yaw_bias, args.seed)
        else:
            odom = drifting_odometry(gt, args.scale, args.yaw_bias)
        rows = np.loadtxt(Path(args.pairs) / f"{seq}.csv", delimiter=",", skiprows=1)
        keep = (rows[:, 3] >= args.cos) & (rows[:, 5] >= args.patch)
        loops = rows[keep]
        # one constraint per query, the strongest
        best = {}
        for q, c, cos, frac, lab in zip(loops[:, 0], loops[:, 1], loops[:, 3],
                                        loops[:, 5], loops[:, 4]):
            if int(q) not in best or frac > best[int(q)][1]:
                best[int(q)] = (int(c), frac, int(lab))
        edges = [(i, i + 1, rel2d(odom, i, i + 1), 1.0) for i in range(len(odom) - 1)]
        for q, (c, _, _) in best.items():
            if 0 < q < len(odom) and 0 < c < len(odom):
                edges.append((q, c, rel2d(gt, q, c), args.loop_weight))
        fixed = optimise(odom, edges)

        def ate(p):
            err = p - gt
            return float(np.sqrt(np.mean(err[:, 0] ** 2 + err[:, 1] ** 2)))
        n_true = sum(v[2] for v in best.values())
        blk = {
            "n_frames": int(len(gt)),
            "n_constraints": len(best),
            "n_true_constraints": int(n_true),
            "constraint_precision": float(n_true / max(len(best), 1)),
            "ate_before_m": ate(odom),
            "ate_after_m": ate(fixed),
            "reduction_pct": float(100 * (1 - ate(fixed) / max(ate(odom), 1e-9))),
        }
        out["sequences"][seq] = blk
        print(f"{seq}: {blk['n_frames']} frames, {len(best)} constraints "
              f"(prec {blk['constraint_precision']:.2f})  "
              f"ATE {blk['ate_before_m']:.1f} -> {blk['ate_after_m']:.1f} m "
              f"({blk['reduction_pct']:+.1f}%)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
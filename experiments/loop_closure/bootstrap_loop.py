"""Confidence interval for the loop-closure gain, using the original solver.

The first attempt reimplemented the graph and the ATE metric and disagreed with the
published numbers by a factor of four, which is why it reported nothing. This version
imports the same two functions the experiment used --- `solve` from
run_measured_posegraph and `sim3_ate` from geometry --- so the only thing that varies
between draws is which edges are in the bag.

    python experiments/loop_closure/bootstrap_loop.py --seq 00 --draws 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "loop_closure"))
sys.path.insert(0, str(REPO / "experiments" / "vo"))

from geometry import sim3_ate                      # noqa: E402
from run_measured_posegraph import solve           # noqa: E402


def load_xyz(path: Path) -> np.ndarray:
    return np.loadtxt(path)[:, [3, 7, 11]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--w-loop", type=float, default=300.0)
    a = ap.parse_args()

    est = load_xyz(Path(rf"D:\bilm_tip\logs\vo_stereo_{a.seq}.txt"))
    gt = load_xyz(REPO.parent / "data" / "kitti_odom" / "dataset" / "poses" / f"{a.seq}.txt")
    n = min(len(est), len(gt))
    est, gt = est[:n], gt[:n]

    res = json.loads((REPO / "experiments" / "loop_closure" / f"results_thr030_{a.seq}.json").read_text())
    sign = res.get("sign", 1)
    edges = [(e["qi"], e["cj"]) for e in res["edges"] if e["cj"] < n]
    targets = [sign * np.array(e["d"]) for e in res["edges"] if e["cj"] < n]

    base = sim3_ate(est, gt)
    full = sim3_ate(solve(est, edges, targets, a.w_loop), gt)
    ok = abs(full - res["ate_loop_m"]) < 0.6
    print(json.dumps({"ate_none": round(base, 3), "ate_full": round(full, 3),
                      "published": res["ate_loop_m"], "reproduces": ok,
                      "edges": len(edges)}))

    rng = np.random.default_rng(0)
    drops = []
    for _ in range(a.draws):
        pick = rng.integers(0, len(edges), len(edges))
        e_sub = [edges[i] for i in pick]
        t_sub = [targets[i] for i in pick]
        drops.append(100 * (1 - sim3_ate(solve(est, e_sub, t_sub, a.w_loop), gt) / base))
    drops = np.array(drops)
    out = {
        "seq": a.seq, "edges": len(edges), "draws": a.draws,
        "ate_none": round(base, 3), "ate_full": round(full, 3),
        "drop_point_pct": round(100 * (1 - full / base), 2),
        "drop_ci95": [round(float(np.percentile(drops, 2.5)), 1),
                      round(float(np.percentile(drops, 97.5)), 1)],
        "reproduces_published": bool(ok),
    }
    print(json.dumps(out))
    (REPO / "experiments" / "loop_closure" / f"results_bootstrap_{a.seq}.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
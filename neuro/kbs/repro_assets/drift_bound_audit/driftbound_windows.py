#!/usr/bin/env python3
"""Per-window dump and alarm sweep behind Section 4.5, "The bound as a loss detector".

Runs the same 25 s windowing as driftbound_eval.py, keeps every window
(e, L, sigma), then scores the decision the calibrated envelope supports:

    alarm  iff  rho * L > tau          (relocalise rather than keep dead reckoning)

Usage:
    python3 driftbound_windows.py --data-root <path to datasets/>

Writes driftbound_windows.json (one row per window) and alarm_eval.json
(the tolerance sweep quoted in the text).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from driftbound_eval import analyse  # noqa: E402

RHO = 1.7138          # p95 of drift per metre on the six closed-loop repeats
TOLERANCES = [40, 50, 60, 75, 100, 150, 200]


def collect(root):
    sets = []
    cl = os.path.join(root, "Repeats_20261205", "closed_loop")
    for s in range(1, 7):
        d = os.path.join(cl, "turn_s%d" % s)
        sets.append(analyse("turn_s%d" % s, "closed", os.path.join(d, "ground_truth.txt"),
                            os.path.join(d, "fusion_pose_ekf.txt")))
    ow = os.path.join(root, "Repeats_20261205", "controls", "oneway_s1")
    sets.append(analyse("oneway_s1", "controls", os.path.join(ow, "ground_truth.txt"),
                        os.path.join(ow, "fusion_pose_ekf.txt")))
    t5 = os.path.join(root, "Repeats_20261205", "town05")
    for s in ["fixed_s2003", "fixed_s2005", "fixed_s2006", "fixed_s2007", "fixed_s2008"]:
        d = os.path.join(t5, s)
        sets.append(analyse(s, "town05", os.path.join(d, "ground_truth.txt"),
                            os.path.join(d, "fusion_pose.txt")))
    k = os.path.join(root, "KITTI07Data_IMU_Fusion")
    sets.append(analyse("KITTI07", "kitti", os.path.join(k, "ground_truth.txt"),
                        os.path.join(k, "fusion_pose.txt")))
    return sets


def cluster_bootstrap(rows, rho, runs, taus, n_boot=5000, seed=0):
    """Resample runs with replacement, since windows inside a run are correlated."""
    rng = np.random.default_rng(seed)
    keys = list(runs)
    out = {}
    for tau in taus:
        ar, mr, hit = [], [], []
        for _ in range(n_boot):
            pick = rng.choice(len(keys), size=len(keys), replace=True)
            A = M = N = 0
            any_miss = False
            for i in pick:
                v = runs[keys[i]]
                vE = np.array([x["e"] for x in v])
                vA = rho * np.array([x["L"] for x in v]) > tau
                A += int(vA.sum())
                m = int(((vE > tau) & ~vA).sum())
                M += m
                any_miss = any_miss or m > 0
                N += len(v)
            ar.append(A / N)
            mr.append(M / N)
            hit.append(any_miss)
        out[str(tau)] = dict(alarm_rate_ci95=[round(float(np.percentile(ar, 2.5)), 4),
                                              round(float(np.percentile(ar, 97.5)), 4)],
                             miss_rate_ci95=[round(float(np.percentile(mr, 2.5)), 4),
                                             round(float(np.percentile(mr, 97.5)), 4)],
                             prob_a_run_misses=round(float(np.mean(hit)), 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--rho", type=float, default=RHO)
    args = ap.parse_args()

    rows = []
    for s in collect(args.data_root):
        for r in s["rows"]:
            rows.append(dict(set=s["name"], group=s["group"], e=r["e"], L=r["L"],
                             sigma=r["sigma"]))
    with open("driftbound_windows.json", "w", encoding="utf-8") as f:
        json.dump(rows, f)

    e = np.array([r["e"] for r in rows])
    arc = np.array([r["L"] for r in rows])
    sweep = []
    runs = {}
    for r in rows:
        runs.setdefault(r["set"], []).append(r)
    for tau in TOLERANCES:
        alarm = args.rho * arc > tau
        quiet = e[~alarm]
        miss = ((e > tau) & (~alarm))
        per_run = {}
        for name, v in runs.items():
            vE = np.array([x["e"] for x in v])
            vA = args.rho * np.array([x["L"] for x in v]) > tau
            per_run[name] = dict(n=len(v), alarms=int(vA.sum()), misses=int(((vE > tau) & ~vA).sum()))
        sweep.append(dict(tau_m=tau,
                          alarm_rate=round(float(alarm.mean()), 4),
                          misses=int(miss.sum()),
                          max_quiet_error_m=round(float(quiet.max()), 1) if quiet.size else None,
                          runs_with_miss=sorted([k for k, v in per_run.items() if v["misses"] > 0]),
                          per_run=per_run))
    res = dict(window_frames=500, window_seconds=25.0, rho_p95_carla=args.rho,
               n_windows=len(rows), n_runs=len(runs),
               source="six closed-loop repeats, one one-way control, five Town05 fixed routes, KITTI 07",
               decision="alarm iff rho*L > tau, i.e. relocalise rather than keep dead reckoning",
               tolerance_sweep=sweep,
               cluster_bootstrap=cluster_bootstrap(rows, args.rho, runs, [75, 100], n_boot=5000),
               note="tolerance read off the same windows; the run, not the window, is the "
                    "resampling unit, since windows inside a run are correlated")
    with open("alarm_eval.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

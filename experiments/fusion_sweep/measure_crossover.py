"""Measure the effective crossover of the deployed visual--vestibular fusion.

Section III-C of the manuscript states a complementary pair of responses with
``wc = 10 rad/s``.  The deployed filter is a Kalman filter, not that pair, so
the number has to be either justified from the data or removed.  This script
takes the route that leaves no room for argument: it treats the logged streams
as a black box and estimates the transfer function the filter actually applies
to the difference between the visual and the inertial velocity,

    r := v_fused - v_imu  ~=  H(w) * (v_vis - v_imu) =: H(w) * d,

by Welch cross-spectra, then fits ``|H| = 1 / sqrt(1 + (w/wc)^2)`` for the
crossover.  The coherence between r and d says whether a single linear
time-invariant description is legitimate at all; where it is not, the fit is
reported but flagged.

    python experiments/fusion_sweep/measure_crossover.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ASSETS = os.path.join(ROOT, "..", "data", "frames", "NLM_Repro_Assets_20261128",
                      "datasets")
SERIES = ("Town07Data_IMU_Fusion", "Town05Data_IMU_Fusion",
          "Town03Data_IMU_Fusion", "KITTI07Data_IMU_Fusion",
          "Town10HDData_IMU_Fusion", "Town01Turnaround_IMU_Fusion")


def read_table(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.asarray([float(r[k]) for r in rows]) for k in rows[0]}


def velocity(pos, t):
    v = np.empty_like(pos)
    v[1:-1] = (pos[2:] - pos[:-2]) / (t[2:] - t[:-2])[:, None]
    v[0] = (pos[1] - pos[0]) / max(t[1] - t[0], 1e-9)
    v[-1] = (pos[-1] - pos[-2]) / max(t[-1] - t[-2], 1e-9)
    return v


def load(name, assets):
    d = os.path.join(assets, name)
    vo = read_table(os.path.join(d, "visual_odometry.txt"))
    fu = read_table(os.path.join(d, "fusion_pose.txt"))
    if not {"vx", "vy", "vz"} <= set(fu):
        return None
    pos_vis = np.column_stack([vo["vo_x"], vo["vo_y"], vo["vo_z"]])
    pos_imu = np.column_stack([fu["imu_pos_x"], fu["imu_pos_y"], fu["imu_pos_z"]])
    v_fus = np.column_stack([fu["vx"], fu["vy"], fu["vz"]])
    t = vo["timestamp"]
    n = min(len(t), len(pos_imu), len(v_fus))
    return {"t": t[:n], "v_vis": velocity(pos_vis[:n], t[:n]),
            "v_imu": velocity(pos_imu[:n], t[:n]), "v_fus": v_fus[:n]}


def estimate(seq, nperseg=1024):
    from scipy import signal

    fs = 1.0 / float(np.median(np.diff(seq["t"])))
    d = (seq["v_vis"] - seq["v_imu"]).ravel()
    r = (seq["v_fus"] - seq["v_imu"]).ravel()
    f, Sdd = signal.welch(d, fs=fs, nperseg=nperseg)
    _, Srd = signal.csd(d, r, fs=fs, nperseg=nperseg)
    _, coh = signal.coherence(d, r, fs=fs, nperseg=nperseg)
    H = Srd / np.maximum(Sdd, 1e-18)
    mag = np.abs(H)
    w = 2 * np.pi * f
    # fit in log space over the band where the coherence is usable
    good = (coh > 0.3) & (w > 0.2) & (w < np.pi * fs)
    if good.sum() < 4:
        return {"wc": None, "coherence": round(float(np.nanmean(coh)), 3),
                "band": 0, "fs": round(fs, 2)}
    lw, lm = np.log(w[good]), np.log(np.clip(mag[good], 1e-6, None))
    # |H| = 1/sqrt(1+(w/wc)^2) -> -2 log|H| = log(1 + (w/wc)^2)
    def loss(log_wc):
        wc = np.exp(log_wc)
        model = -0.5 * np.log1p((w[good] / wc) ** 2)
        return float(np.sum((lm - model) ** 2))

    grid = np.linspace(np.log(0.2), np.log(200.0), 400)
    log_wc = grid[int(np.argmin([loss(g) for g in grid]))]
    return {"wc": round(float(np.exp(log_wc)), 2),
            "coherence": round(float(np.nanmean(coh[good])), 3),
            "band": int(good.sum()), "fs": round(fs, 2),
            "fit_rmse_log": round(float(np.sqrt(loss(log_wc) / good.sum())), 3)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", default=os.path.abspath(ASSETS))
    ap.add_argument("--seqs", default=",".join(SERIES))
    ap.add_argument("--json", default=os.path.join(HERE, "results_crossover.json"))
    args = ap.parse_args(argv)

    out = {}
    for name in [s.strip() for s in args.seqs.split(",") if s.strip()]:
        if not os.path.exists(os.path.join(args.assets, name, "fusion_pose.txt")):
            continue
        seq = load(name, args.assets)
        if seq is None:
            print(f"  {name}: no fused-velocity columns, skipped")
            continue
        e = estimate(seq)
        out[name] = e
        print(f"  {name}: wc={e['wc']} rad/s  coherence={e['coherence']}  "
              f"band={e['band']}  fs={e['fs']} Hz")
    wcs = [v["wc"] for v in out.values() if v["wc"]]
    if wcs:
        print(f"  median wc = {np.median(wcs):.2f} rad/s over {len(wcs)} sequences")
        out["_summary"] = {"median_wc": round(float(np.median(wcs)), 2),
                           "n": len(wcs),
                           "coherence_median": round(float(np.median(
                               [v["coherence"] for v in out.values() if v["wc"]])), 3)}
    with open(args.json, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
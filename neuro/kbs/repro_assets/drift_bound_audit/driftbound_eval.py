#!/usr/bin/env python3
"""Coverage audit for the DriftBound query (Supplementary Section S.8).

Three candidate intervals are scored against the realised drift of 25 s
segments: a covariance interval built from the uncertainty field that the
EKF pose stream logs, a calibrated envelope rho * L with rho estimated on the
six closed-loop repeats only, and the assumption-free envelope 2 L.

Usage:
    python3 driftbound_eval.py --data-root <path to the archived datasets>

The root is expected to contain
    Repeats_20261205/closed_loop/turn_s{1..6}/   ground_truth.txt, fusion_pose_ekf.txt
    Repeats_20261205/controls/oneway_s1/         ground_truth.txt, fusion_pose_ekf.txt
    Repeats_20261205/town05/fixed_s200{3,5,6,7,8}/ ground_truth.txt, fusion_pose.txt
    KITTI07Data_IMU_Fusion/                      ground_truth.txt, fusion_pose.txt

Output: driftbound_eval.json in the working directory.
"""
import argparse
import json
import os

import numpy as np

WIN = 500          # 25 s at 20 Hz


def load_csv(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        head = [h.strip() for h in f.readline().strip().split(",")]
    return np.genfromtxt(path, delimiter=",", names=True, dtype=float), head


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    cov = (dst - mu_d).T @ (src - mu_s) / len(src)
    u, _, vt = np.linalg.svd(cov)
    e = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        e[2, 2] = -1
    r = u @ e @ vt
    return r, mu_d - r @ mu_s


def analyse(name, group, gt_path, est_path, win=WIN):
    gt, _ = load_csv(gt_path)
    est, heads = load_csv(est_path)
    tg, te = gt["timestamp"], est["timestamp"]
    pg = np.vstack([gt["pos_x"], gt["pos_y"], gt["pos_z"]]).T
    pe = np.vstack([est["pos_x"], est["pos_y"], est["pos_z"]]).T
    pgi = np.vstack([np.interp(te, tg, pg[:, k]) for k in range(3)]).T
    keep = (te >= tg[0]) & (te <= tg[-1])
    te, pe, pgi = te[keep], pe[keep], pgi[keep]
    r, t = umeyama(pe, pgi)
    pa = (r @ pe.T).T + t
    ch = [h for h in heads if h.startswith("uncert")]
    sig = None
    if len(ch) == 3:
        v = np.vstack([est[ch[0]], est[ch[1]], est[ch[2]]]).T[keep]
        sig = np.sqrt(np.abs(v))      # the field is read as a variance
    rows = []
    for i in range(0, len(te) - win + 1, win):
        j = i + win - 1
        e = float(np.linalg.norm((pa[j] - pa[i]) - (pgi[j] - pgi[i])))
        arc = float(np.linalg.norm(np.diff(pgi[i:j + 1], axis=0), axis=1).sum())
        s = float(np.mean(sig[i]) + np.mean(sig[j])) if sig is not None else float("nan")
        rows.append(dict(e=e, L=arc, sigma=s))
    return dict(name=name, group=group, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--win", type=int, default=WIN)
    args = ap.parse_args()
    b = args.data_root

    sets = []
    cl = os.path.join(b, "Repeats_20261205", "closed_loop")
    for s in range(1, 7):
        d = os.path.join(cl, "turn_s%d" % s)
        sets.append(analyse("turn_s%d" % s, "closed",
                            os.path.join(d, "ground_truth.txt"),
                            os.path.join(d, "fusion_pose_ekf.txt"), args.win))
    ow = os.path.join(b, "Repeats_20261205", "controls", "oneway_s1")
    sets.append(analyse("oneway_s1", "controls",
                        os.path.join(ow, "ground_truth.txt"),
                        os.path.join(ow, "fusion_pose_ekf.txt"), args.win))
    t5 = os.path.join(b, "Repeats_20261205", "town05")
    for s in ["fixed_s2003", "fixed_s2005", "fixed_s2006", "fixed_s2007", "fixed_s2008"]:
        d = os.path.join(t5, s)
        sets.append(analyse(s, "town05",
                            os.path.join(d, "ground_truth.txt"),
                            os.path.join(d, "fusion_pose.txt"), args.win))
    k = os.path.join(b, "KITTI07Data_IMU_Fusion")
    sets.append(analyse("KITTI07", "kitti",
                        os.path.join(k, "ground_truth.txt"),
                        os.path.join(k, "fusion_pose.txt"), args.win))

    def ratios(group):
        out = []
        for s in sets:
            if s["group"] == group:
                out += [r["e"] / max(r["L"], 1e-9) for r in s["rows"]]
        return np.array(out)

    rho = float(np.percentile(ratios("closed"), 95))

    def cover(group):
        n = a = c = d = 0
        for s in sets:
            if s["group"] != group:
                continue
            for r in s["rows"]:
                n += 1
                a += r["e"] <= 3.0 * np.sqrt(2.0) * r["sigma"]
                c += r["e"] <= rho * r["L"]
                d += r["e"] <= 2.0 * r["L"]
        return n, a / n, c / n, d / n

    groups = {}
    for g in ["closed", "controls", "town05", "kitti"]:
        n, cov_sigma, cov_rho, cov_2l = cover(g)
        groups[g] = dict(n=n, cov_sigma3=round(cov_sigma, 4),
                         cov_rhoL=round(cov_rho, 4), cov_2L=round(cov_2l, 4))

    sig = np.concatenate([[r["sigma"] for r in s["rows"]] for s in sets])
    err = np.concatenate([[r["e"] for r in s["rows"]] for s in sets])
    res = dict(window_frames=args.win, rho_p95=rho, groups=groups,
               sigma_median_m=round(float(np.median(sig)), 4),
               err_median_m=round(float(np.median(err)), 2),
               err_over_interval_median=round(float(np.median(err / (3 * np.sqrt(2) * sig))), 2))
    with open("driftbound_eval.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

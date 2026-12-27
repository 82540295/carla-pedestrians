"""Per-frame metric displacement from a rectified stereo pair, for the main loop.

stereo_metric.py answers "is the scale measurable"; this answers "what number does the
core get, frame by frame". The core's dorsal path currently integrates
`transV = minDiffIntensityRot * ODO_TRANS_V_SCALE`, a brightness residual times a
hand-set gain. This writes the same quantity measured instead: the translation between
consecutive frames in metres, from disparity depth plus PnP, with no constant in it.

    python experiments/vo/stereo_displacement.py --seq 00 --frames 240

Output columns: frame, dist_m, yaw_deg, inliers, gt_dist_m. Rows where the pair could
not be solved are written with dist_m = -1 so the consumer does not silently shift.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from stereo_metric import DATA, disparity, load_gt, metric_motion, read_gray


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--stride", type=int, default=1, help="frames between samples")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    gt = load_gt(a.seq)
    seq_dir = DATA / "sequences" / a.seq
    idxs = list(range(0, min(len(gt) - 1, a.frames * a.stride), a.stride))
    out = Path(a.out) if a.out else (
        Path(__file__).resolve().parent / "results" / f"stereo_disp_{a.seq}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    rows, solved = [], 0
    for k in range(len(idxs) - 1):
        t, t1 = idxs[k], idxs[k + 1]
        l0 = read_gray(seq_dir / "image_0" / f"{t:06d}.png")
        r0 = read_gray(seq_dir / "image_1" / f"{t:06d}.png")
        l1 = read_gray(seq_dir / "image_0" / f"{t1:06d}.png")
        got = metric_motion(l0, l1, disparity(l0, r0))
        G0, G1 = gt[t], gt[t1]
        true = float(np.linalg.norm((G1 - G0)[:3, 3]))
        if got is None:
            rows.append((t, -1.0, 0.0, 0, true))
            continue
        T, n_in = got
        yaw = float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))
        rows.append((t, float(np.linalg.norm(T[:3, 3])), yaw, n_in, true))
        solved += 1

    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "dist_m", "yaw_deg", "inliers", "gt_dist_m"])
        w.writerows(rows)

    d = np.array([r[1] for r in rows])
    g = np.array([r[4] for r in rows])
    ok = (d > 0) & (g > 0.05)
    err = np.abs(d[ok] - g[ok]) / g[ok]
    print({"rows": len(rows), "solved": solved,
           "rel_err_median_pct": round(float(np.median(err)) * 100, 2) if ok.any() else None,
           "out": str(out)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
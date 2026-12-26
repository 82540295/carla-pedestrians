"""How often does the trajectory disagree with a revisit it should honour?

RMS ATE hides the one property the loop experiment depends on: at a place the
vehicle returns to, the two visits should be close together. Frame 891 sits 385 m
from frame 0 while ground truth puts them 5.4 m apart, and that single failure is
invisible in a 24.9 m RMS.

Usage: python experiments/loop_closure/revisit_error.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "vo"))
from run_measured_posegraph import load_poses  # noqa: E402


def main():
    poses = load_poses(r"D:\bilm_tip\logs\vo_stereo_00.txt")
    est = np.array([p[:3, 3] for p in poses])
    gt = np.loadtxt(r"D:\bilm_tip\data\kitti_odom\dataset\poses\00.txt")[:, [3, 7, 11]][: len(est)]

    rows = []
    with open("experiments/vpr_external/pairs_kitti/00.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if float(r["label"]) < 1:
                continue
            qi, cj = int(float(r["qi"])), int(float(r["cj"]))
            if cj - qi < 100:
                continue
            e = np.linalg.norm(est[cj] - est[qi])
            g = np.linalg.norm(gt[cj] - gt[qi])
            rows.append((qi, cj, e, g))

    err = np.array([abs(e - g) for _, _, e, g in rows])
    print(f"revisit pairs {len(rows)}")
    for q in (50, 75, 90, 95, 99):
        print(f"  p{q:<2} error {np.percentile(err, q):8.1f} m")
    print(f"  max      error {err.max():8.1f} m")
    for thr in (5, 20, 50, 100):
        print(f"  pairs off by more than {thr:>3} m: {int((err > thr).sum()):4d} "
              f"({100 * (err > thr).mean():.1f}%)")


if __name__ == "__main__":
    main()
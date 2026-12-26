"""Do the candidate pair file's indices and distances agree with ground truth?

Two facts cannot both be true: pair (0, 891) is labelled as a revisit 5.4 m apart,
the trajectory puts those frames 385 m apart, and the aggregate over 801 pairs
says nothing is off by more than 9.2 m. Either the row is not in the aggregate or
dist_m is not what it claims. This prints both for a few rows.

Usage: python experiments/loop_closure/check_pair_indices.py
"""
import csv

import numpy as np

gt = np.loadtxt(r"D:\bilm_tip\data\kitti_odom\dataset\poses\00.txt")[:, [3, 7, 11]]

rows = list(csv.DictReader(open("experiments/vpr_external/pairs_kitti/00.csv", newline="")))
print(f"rows {len(rows)}  labelled {sum(1 for r in rows if float(r['label']) >= 1)}")
print(f"{'qi':>5} {'cj':>6} {'dist_m':>8} {'gt_dist':>8} {'label':>6} {'gap':>6}")
for r in rows[:6]:
    qi, cj = int(float(r["qi"])), int(float(r["cj"]))
    print(f"{qi:>5} {cj:>6} {float(r['dist_m']):8.2f} "
          f"{np.linalg.norm(gt[cj] - gt[qi]):8.2f} {float(r['label']):6.2f} {cj - qi:6d}")

sub = [r for r in rows if float(r["label"]) >= 1 and int(float(r["cj"])) - int(float(r["qi"])) >= 100]
diffs = [abs(float(r["dist_m"]) - np.linalg.norm(gt[int(float(r["cj"]))] - gt[int(float(r["qi"]))]))
         for r in sub]
print(f"\nlabelled with gap>=100: {len(sub)}")
print(f"|dist_m - gt_dist| median {np.median(diffs):.3f}  max {max(diffs):.3f}")
print("pair (0,891) present:",
      any(int(float(r["qi"])) == 0 and int(float(r["cj"])) == 891 for r in sub))
"""Relabel the candidate pairs by what a loop actually is, then judge again.

The shipped label marks pairs closer than 10 m, which is a proximity flag, not a
"same place" flag: descriptor similarity separates it almost perfectly and any judge
scores 1.000. This relabels from ground-truth poses --- same place means within 5 m and
within 60 degrees of heading; not a loop means beyond 20 m; the band between them is
excluded rather than guessed --- and then recomputes the decision-level comparison.

    python experiments/vpr_external/relabel_pairs.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PAIRS = REPO / "experiments" / "vpr_external" / "pairs_kitti"
POSES = REPO.parent / "data" / "kitti_odom" / "dataset" / "poses"
STRIDE = 5
SAME_M, SAME_DEG = 5.0, 60.0
FAR_M = 20.0


def poses(seq: str):
    m = np.loadtxt(POSES / f"{seq}.txt").reshape(-1, 3, 4)
    return m[:, :3, 3], m[:, :3, 2]      # centres, forward axes


def classify(c, d):
    if c < SAME_M and d < SAME_DEG:
        return 1
    if c > FAR_M:
        return 0
    return -1


def main() -> int:
    report = {}
    for seq in ("00", "05", "06"):
        centres, fwd = poses(seq)
        rows, labels = [], []
        with (PAIRS / f"{seq}.csv").open(newline="") as fh:
            for r in csv.DictReader(fh):
                qi, cj = int(float(r["qi"])) * STRIDE, int(float(r["cj"])) * STRIDE
                if cj >= len(centres):
                    continue
                dist = float(np.linalg.norm(centres[cj] - centres[qi]))
                cosang = float(np.clip(fwd[qi] @ fwd[cj], -1, 1))
                deg = float(np.degrees(np.arccos(cosang)))
                lab = classify(dist, deg)
                if lab < 0:
                    continue
                rows.append((qi, cj, dist, deg, float(r["cos"]), float(r["frac090"]), lab))
                labels.append(lab)

        dest = PAIRS / f"{seq}_metric.csv"
        with dest.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["qi", "cj", "dist_m", "yaw_deg", "cos", "frac090", "label"])
            w.writerows(rows)

        lab = np.array(labels)
        report[seq] = {
            "kept": int(len(lab)),
            "positives": int(lab.sum()),
            "negative": int((lab == 0).sum()),
            "positive_rate": round(float(lab.mean()), 3),
        }
        print(seq, report[seq])
    out = REPO / "experiments" / "vpr_external" / "results_relabel.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
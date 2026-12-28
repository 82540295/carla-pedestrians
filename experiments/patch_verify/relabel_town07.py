"""Relabel the Town07 candidate pairs against ground truth, in the spec's terms.

The inherited labels put 529 of these pairs in the positive class while ground truth puts
every one of them at least 78 m apart. Rather than trust either side, this recomputes
distance and heading difference from `ground_truth.txt` and checks its own index
convention against the `dist_m` column that shipped with the file: if the convention is
wrong, the recomputed distances will not match the stored ones, and the script says so
before it writes anything.

    python experiments/patch_verify/relabel_town07.py

The `dist_m` agreement is the whole point of the check. A label file cannot be fixed by
recomputing labels with the same broken indexing that produced it.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
GT = REPO.parent / "data" / "frames" / "NLM_Repro_Assets_20261128" / "datasets" / "Town07Data_IMU_Fusion" / "ground_truth.txt"
PAIRS = REPO / "experiments" / "patch_verify" / "pairs" / "Town07.csv"

NEAR, FAR = 5.0, 20.0
YAW_MAX = 60.0


def wrap(a):
    return np.degrees(np.arctan2(np.sin(a), np.cos(a)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offset", type=int, default=0,
                    help="added to qi/cj before indexing ground truth")
    a = ap.parse_args(argv)

    gt = np.genfromtxt(GT, delimiter=",", names=True)
    xyz = np.stack([gt["pos_x"], gt["pos_y"], gt["pos_z"]], 1)
    yaw = gt["yaw"].astype(float)
    print(f"frames on disk {len(xyz)}  (ground truth rows {len(yaw)})")

    rows = list(csv.DictReader(PAIRS.open(newline="", encoding="utf-8")))
    print(f"pairs {len(rows)}")

    worst = 0.0
    for r in rows:
        i, j = int(float(r["qi"])) + a.offset, int(float(r["cj"])) + a.offset
        if i >= len(xyz) or j >= len(xyz):
            print(f"index out of range: {i},{j}")
            return 1
        d = float(np.linalg.norm(xyz[i] - xyz[j]))
        worst = max(worst, abs(d - float(r["dist_m"])))
    print(f"max |recomputed - stored| distance: {worst:.3f} m  -> "
          f"{'convention agrees' if worst < 0.05 else 'CONVENTION DISAGREES'}")

    out, npos, nneg, nexc = [], 0, 0, 0
    for r in rows:
        i, j = int(float(r["qi"])) + a.offset, int(float(r["cj"])) + a.offset
        d = float(np.linalg.norm(xyz[i] - xyz[j]))
        dyaw = abs(float(wrap(yaw[j] - yaw[i])))
        if d < NEAR and dyaw < YAW_MAX:
            lab = 1
            npos += 1
        elif d > FAR:
            lab = 0
            nneg += 1
        else:
            lab = -1
            nexc += 1
        out.append({**r, "dist_m": f"{d:.3f}", "dyaw_deg": f"{dyaw:.2f}",
                    "label_old": int(float(r["label"])), "label": lab})

    print(f"positives {npos}  negatives {nneg}  excluded {nexc}")
    old_pos = [o for o in out if o["label_old"] == 1]
    if old_pos:
        d_old = np.array([float(o["dist_m"]) for o in old_pos])
        print(f"inherited positives {len(old_pos)}: distance min {d_old.min():.2f} "
              f"median {np.median(d_old):.2f} m; still positive {sum(o['label'] == 1 for o in old_pos)}")
    new_pos = [o for o in out if o["label"] == 1]
    if new_pos:
        d_new = np.array([float(o["dist_m"]) for o in new_pos])
        y_new = np.array([float(o["dyaw_deg"]) for o in new_pos])
        print(f"new positives distance max {d_new.max():.2f} m, dyaw max {y_new.max():.1f} deg")
        print(f"  of which were labelled positive before: {sum(o['label_old'] == 1 for o in new_pos)}")

    dst = PAIRS.with_name("Town07_relabelled.csv")
    with dst.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print({"out": str(dst)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
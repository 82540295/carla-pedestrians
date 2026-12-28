"""Does the saturation survive once stopped frames are removed?

Town07 carries pairs at 0.00 m that are the same image, i.e. the vehicle was parked. Those
inflate any acceptance statistic, and the saturation monitor is an acceptance statistic, so
the monitor may have been reading the handbrake rather than the architecture. This splits the
candidate set by whether either endpoint sits in a stopped stretch and reports both.

    python experiments/loop_closure/stationary_check.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent / "data" / "frames" / "NLM_Repro_Assets_20261128" / "datasets"
STOP = 0.02  # metres between consecutive frames


def stationary(d: Path):
    gt = np.genfromtxt(d / "ground_truth.txt", delimiter=",", names=True)
    xyz = np.stack([gt["pos_x"], gt["pos_y"], gt["pos_z"]], 1)
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    flag = np.zeros(len(xyz), bool)
    flag[:-1] |= step < STOP
    flag[1:] |= step < STOP
    return flag, len(xyz), float((step < STOP).mean())


def main() -> int:
    print("stopped-frame share of each sequence (consecutive step < 0.02 m):")
    for town in ("Town03", "Town05", "Town07", "Town10HD"):
        d = ROOT / f"{town}Data_IMU_Fusion"
        if not d.exists():
            continue
        flag, n, share = stationary(d)
        print(f"  {town:9s} frames {n:5d}  stopped {share * 100:5.1f}%  flagged {flag.sum():5d}")

    d = ROOT / "Town07Data_IMU_Fusion"
    flag, n, _ = stationary(d)
    rows = list(csv.DictReader((REPO / "experiments" / "patch_verify" / "pairs" / "Town07_clean.csv")
                               .open(newline="", encoding="utf-8")))
    rec = []
    for r in rows:
        i, j = int(r["qi"]), int(r["cj"])
        if i >= n or j >= n:
            continue
        y = int(r["label"])
        if y < 0:
            continue
        inl, mt = int(r["inliers"]), int(r["matches"])
        geo = inl >= 10 and inl / max(mt, 1) >= 0.10
        pat = float(r["frac090_new"]) >= 0.30
        rec.append((y, geo, pat, flag[i] or flag[j], float(r["dist_m"])))

    y = np.array([r[0] for r in rec])
    geo = np.array([r[1] for r in rec], bool)
    pat = np.array([r[2] for r in rec], bool)
    stop = np.array([r[3] for r in rec], bool)
    d = np.array([r[4] for r in rec])

    def show(name, sel):
        if sel.sum() == 0:
            print(f"  {name}: empty")
            return
        npos = int((y[sel] == 1).sum())
        for gname, g in (("geo", geo[sel]), ("patch", pat[sel])):
            k, tp = int(g.sum()), int((g & (y[sel] == 1)).sum())
            print(f"  {name:22s} {gname:6s} pairs {int(sel.sum()):5d} pos {npos:4d} "
                  f"acc {k:5d} ({k / sel.sum() * 100:5.1f}%) P {tp / max(k, 1) * 100:6.2f}% "
                  f"R {tp / max(npos, 1) * 100:6.2f}%")

    print("\nTown07, 10000-pair candidate set:")
    show("all", np.ones(len(rec), bool))
    show("either end stopped", stop)
    show("both ends moving", ~stop)
    print(f"\n  pairs at 0.00 m: {int((d < 0.01).sum())}, of which positive "
          f"{int(((d < 0.01) & (y == 1)).sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
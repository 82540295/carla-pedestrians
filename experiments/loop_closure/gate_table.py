"""One table: both gates and their cascade, on every sequence, at frozen thresholds.

Nothing here is tuned. The geometric rule is the point chosen on 00 (px=1.0, inliers >= 10
and at least 10% of raw matches); the patch rule is 0.30, carried over from the KITTI
work. Each sequence is scored on its own labels, all relabelled against the spec.

    python experiments/loop_closure/gate_table.py

The two gates fail on opposite sequences, which is the paper's argument: geometry settles
textured urban driving, patch settles the repetitive town where geometry cannot.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
LC = REPO / "experiments" / "loop_closure"
PV = REPO / "experiments" / "patch_verify" / "pairs"


def pr(sel, y):
    n, tp = int(sel.sum()), int((sel & (y == 1)).sum())
    npos = int((y == 1).sum())
    return n, tp, (tp / n if n else 0.0), (tp / npos if npos else 0.0)


def main() -> int:
    rows_out = []
    print(f"{'seq':4s} {'n':>6s} {'pos':>5s} {'gate':9s} {'acc':>6s} {'tp':>5s} {'P':>7s} {'R':>7s}")
    for seq in ("00", "05", "06"):
        rows = list(csv.DictReader((LC / f"results_gatefeat_{seq}.csv").open(newline="", encoding="utf-8")))
        y = np.array([int(float(r["label"])) for r in rows])
        inl = np.array([int(r["inl_10"]) for r in rows])
        mt = np.array([int(r["matches"]) for r in rows])
        geo = (inl >= 10) & (inl / np.maximum(mt, 1) >= 0.10)
        n, tp, p, rc = pr(geo, y)
        print(f"{seq:4s} {len(rows):6d} {int((y == 1).sum()):5d} {'geo':9s} {n:6d} {tp:5d} "
              f"{p * 100:6.2f}% {rc * 100:6.2f}%")
        rows_out.append((seq, len(rows), int((y == 1).sum()), "geo", n, tp, p, rc))

    rows = list(csv.DictReader((PV / "Town07_clean.csv").open(newline="", encoding="utf-8")))
    y = np.array([int(r["label"]) for r in rows])
    inl = np.array([int(r["inliers"]) for r in rows])
    mt = np.array([int(r["matches"]) for r in rows])
    frac = np.array([float(r["frac090_new"]) for r in rows])
    geo = (inl >= 10) & (inl / np.maximum(mt, 1) >= 0.10)
    patch = frac >= 0.30
    for name, sel in (("geo", geo), ("patch", patch), ("geo&patch", geo & patch), ("geo|patch", geo | patch)):
        n, tp, p, rc = pr(sel, y)
        print(f"{'07':4s} {len(rows):6d} {int((y == 1).sum()):5d} {name:9s} {n:6d} {tp:5d} "
              f"{p * 100:6.2f}% {rc * 100:6.2f}%")
        rows_out.append(("07", len(rows), int((y == 1).sum()), name, n, tp, p, rc))

    dst = LC / "results_gate_table.csv"
    with dst.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["seq", "candidates", "positives", "gate", "accepted", "true_accept", "precision", "recall"])
        for r in rows_out:
            w.writerow([r[0], r[1], r[2], r[3], r[4], r[5], f"{r[6]:.4f}", f"{r[7]:.4f}"])
    print({"out": str(dst)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
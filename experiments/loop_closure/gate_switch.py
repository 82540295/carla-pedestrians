"""Is patch a rescue gate or a refinement gate?

Two questions decide how patch enters the method, and neither needs a new run.

1. Is there one share threshold that clears precision >= 0.90 and recall >= 0.80 on all
   four sequences? If yes, no switching rule is needed at all.
2. Does patch ever accept a true pair the geometric gate rejects? If it never does, patch
   is a pure refinement -- it cannot rescue recall anywhere, and the design is "geometry
   first, patch second" with no sequence-specific branch, which is the only version that
   survives the reviewer question "how does the system know which town it is in".

    python experiments/loop_closure/gate_switch.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
LC = REPO / "experiments" / "loop_closure"
PV = REPO / "experiments" / "patch_verify" / "pairs"


def load(seq):
    if seq == "07":
        rows = list(csv.DictReader((PV / "Town07_clean.csv").open(newline="", encoding="utf-8")))
        return (np.array([int(r["label"]) for r in rows]),
                np.array([int(r["inliers"]) for r in rows]),
                np.array([int(r["matches"]) for r in rows]),
                np.array([float(r["frac090_new"]) for r in rows]))
    rows = list(csv.DictReader((LC / f"results_gatefeat_{seq}.csv").open(newline="", encoding="utf-8")))
    return (np.array([int(float(r["label"])) for r in rows]),
            np.array([int(r["inl_10"]) for r in rows]),
            np.array([int(r["matches"]) for r in rows]),
            np.full(len(rows), np.nan))


def pr(sel, y):
    n, tp = int(sel.sum()), int((sel & (y == 1)).sum())
    return tp / n if n else 0.0, tp / max(int((y == 1).sum()), 1)


def main() -> int:
    data = {s: load(s) for s in ("00", "05", "06", "07")}

    print("question 1: one share threshold for all four?")
    print(f"{'share':>6s} " + " ".join(f"{s:>15s}" for s in data))
    common = []
    for sh in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        cells, okall = [], True
        for s, (y, inl, mt, _) in data.items():
            sel = (inl >= 10) & (inl / np.maximum(mt, 1) >= sh)
            p, r = pr(sel & (y >= 0), y)
            cells.append(f"P{p * 100:5.1f} R{r * 100:5.1f}")
            okall &= p >= 0.90 and r >= 0.80
        print(f"{sh:6.2f} " + " ".join(f"{c:>15s}" for c in cells) + ("   <== clears all" if okall else ""))
        if okall:
            common.append(sh)
    print("common thresholds:", common or "none")

    print("\nquestion 2: does patch accept any true pair that geometry rejects?")
    for s, (y, inl, mt, frac) in data.items():
        if np.isnan(frac).all():
            print(f"  {s}: no patch column in this file")
            continue
        geo = (inl >= 10) & (inl / np.maximum(mt, 1) >= 0.10)
        patch = frac >= 0.30
        extra = int((patch & ~geo & (y == 1)).sum())
        lost = int((geo & ~patch & (y == 1)).sum())
        print(f"  {s}: patch accepts {int(patch.sum()):5d} (true {int((patch & (y == 1)).sum()):4d}), "
              f"rescued beyond geometry {extra}, true edges geometry alone keeps but patch drops {lost}")

    print("\nback to 00 via three_arm (patch vs ORB, cosine >= 0.94):")
    rows = list(csv.DictReader((LC / "results_three_arm_00.csv").open(newline="", encoding="utf-8")))
    y = np.array([int(float(r["label"])) for r in rows])
    cos = np.array([float(r["cos"]) for r in rows])
    frac = np.array([float(r["frac090"]) for r in rows])
    orb = np.array([int(r["orb_ok"]) for r in rows], bool)
    patch = frac >= 0.30
    base = cos >= 0.94
    print(f"  within cos>=0.94: orb {int((base & orb).sum())} patch {int((base & patch).sum())}")
    print(f"  patch true & orb false: {int((base & patch & ~orb & (y == 1)).sum())}")
    print(f"  orb true & patch false: {int((base & orb & ~patch & (y == 1)).sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
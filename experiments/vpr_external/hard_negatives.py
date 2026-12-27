"""How many look-alikes are not the same place? The pairs a judge exists for.

A candidate set built by retrieval contains mostly easy negatives: distant frames that
also look different. The pairs that matter are the ones above the descriptor gate but
far away on the ground --- those are the pairs an operating point must refuse. This
counts them and reports what patch agreement says about them.

    python experiments/vpr_external/hard_negatives.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PAIRS = REPO / "experiments" / "vpr_external" / "pairs_kitti"
COS_GATE = 0.90


def main() -> int:
    report = {}
    for seq in ("00", "05", "06"):
        path = PAIRS / f"{seq}_metric.csv"
        hard_cos, hard_frac, easy = [], [], 0
        with path.open(newline="") as fh:
            for r in csv.DictReader(fh):
                cos, frac, lab = float(r["cos"]), float(r["frac090"]), int(float(r["label"]))
                if lab == 1:
                    continue
                if cos >= COS_GATE:
                    hard_cos.append(cos)
                    hard_frac.append(frac)
                else:
                    easy += 1
        hard_frac = np.array(hard_frac) if hard_frac else np.array([np.nan])
        report[seq] = {
            "easy_negatives": easy,
            "hard_negatives": int(len(hard_cos)),
            "frac_median_hard": round(float(np.nanmedian(hard_frac)), 3),
            "frac_below_030": int(np.sum(hard_frac < 0.30)),
            "frac_below_030_pct": round(float(np.mean(hard_frac < 0.30) * 100), 1)
            if len(hard_cos) else 0.0,
        }
        print(seq, report[seq])
    out = REPO / "experiments" / "vpr_external" / "results_hard_negatives.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""Decision-level comparison, done fairly.

The first version of this script swept the patch threshold only over rows that already
passed the cosine gate, which caps recall and makes the comparison meaningless: it
scored 0.666 against a descriptor-only 0.999. Both judges must be allowed to trade
precision for recall over the same rows, so the gate is swept in two dimensions and
the achievable precision is reported as an envelope over recall.

    python experiments/vpr_external/pr_curves.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PAIRS = REPO / "experiments" / "vpr_external" / "pairs_kitti"


def load(seq: str):
    cos, frac, lab = [], [], []
    with (PAIRS / f"{seq}_metric.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            cos.append(float(r["cos"]))
            frac.append(float(r["frac090"]))
            lab.append(int(float(r["label"])))
    return np.array(cos), np.array(frac), np.array(lab)


def curve(pred_sets, labels):
    """Precision-recall points from a list of boolean masks."""
    pos = int(labels.sum())
    pts = []
    for m in pred_sets:
        tp = int(np.sum(m & (labels == 1)))
        fp = int(np.sum(m & (labels == 0)))
        if tp == 0:
            continue
        pts.append((tp / pos, tp / (tp + fp)))
    return pts


def envelope_area(pts) -> float:
    """Area under the achievable-precision envelope, integrated over recall."""
    if not pts:
        return 0.0
    pts = sorted(pts)
    area, prev_r, best = 0.0, 0.0, 0.0
    for r, p in pts:
        best = max(best, p)
        area += best * (r - prev_r)
        prev_r = r
    return float(area)


def main() -> int:
    out = {}
    cosT = np.linspace(0.60, 0.99, 40)
    fracT = np.linspace(0.00, 0.60, 31)
    for seq in ("00", "05", "06"):
        cos, frac, lab = load(seq)
        if lab.sum() in (0, len(lab)):
            out[seq] = {"skipped": "degenerate labels", "n": int(len(lab))}
            continue

        desc = curve([cos >= t for t in cosT], lab)
        both = curve([(cos >= c) & (frac >= f) for c in cosT for f in fracT], lab)

        out[seq] = {
            "n": int(len(lab)),
            "positives": int(lab.sum()),
            "area_descriptor": round(envelope_area(desc), 3),
            "area_descriptor_plus_patch": round(envelope_area(both), 3),
            "max_recall_descriptor": round(max(r for r, _ in desc), 3),
            "max_recall_both": round(max(r for r, _ in both), 3),
        }
        print(seq, out[seq])
    dest = REPO / "experiments" / "vpr_external" / "results_pr_judge.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
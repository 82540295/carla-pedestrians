"""Two-pathway ablation on candidate rows that already carry both scores.

Identity  (ventral):  global descriptor cosine, threshold 0.90 (deployed).
Consistency (dorsal): per-patch agreement frac090, threshold 0.20 (deployed).

Four rules on the same rows:
  I  identity only      cos >= 0.90
  S  consistency only   frac >= 0.20
  P  parallel           either one
  C  cascade (deployed) both

Reported per sequence: accepted count, precision, recall, F1. The point of the
table is not which rule wins on F1.

RESULT (2026-12-26): the conjunction is degenerate on the shortlist. cos>=0.90
holds for almost every candidate row, so C reproduces S and P reproduces I: the
identity test does not bind once retrieval has already ranked the rows. The
honest reading is that the two pathways occupy different roles in the pipeline
--- identity proposes (high recall, precision 0.13), consistency judges
(precision 1.00, recall 0.18) --- not that two comparable tests are ANDed on the
same candidate set. The CARLA files are excluded: Town03 carries no positives
and Town05 disagrees with the published Town07 numbers, so their label column
cannot be used for this table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
COS_T, FRAC_T = 0.90, 0.20


def load(path: Path):
    rows = np.genfromtxt(path, delimiter=",", names=True)
    return rows["cos"], rows["frac090"], rows["label"].astype(int)


def score(cos, frac, label, rule: str) -> dict:
    if rule == "I":
        acc = cos >= COS_T
    elif rule == "S":
        acc = frac >= FRAC_T
    elif rule == "P":
        acc = (cos >= COS_T) | (frac >= FRAC_T)
    else:
        acc = (cos >= COS_T) & (frac >= FRAC_T)
    tp = int((acc & (label == 1)).sum())
    fp = int((acc & (label == 0)).sum())
    fn = int((~acc & (label == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"accepted": int(acc.sum()), "tp": tp, "fp": fp,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kitti", default=str(REPO / "experiments/vpr_external/pairs_kitti"))
    ap.add_argument("--carla", default=str(REPO / "experiments/patch_verify/pairs"))
    ap.add_argument("--out", default=str(REPO / "experiments/ablation_pathways/results_pathways.json"))
    args = ap.parse_args()

    out = {"protocol": {"cos_threshold": COS_T, "frac_threshold": FRAC_T,
                        "rules": {"I": "cos>=0.90", "S": "frac>=0.20",
                                  "P": "I or S", "C": "I and S (deployed)"}},
           "sequences": {}}

    jobs = []
    for d, suffix in ((Path(args.kitti), ".csv"), (Path(args.carla), ".csv")):
        if not d.exists():
            continue
        for f in sorted(d.glob(f"*{suffix}")):
            if "_cosplace" in f.name or "_dinov2vlad" in f.name:
                continue
            jobs.append(f)

    for f in jobs:
        cos, frac, label = load(f)
        blk = {r: score(cos, frac, label, r) for r in ("I", "S", "P", "C")}
        blk["n_rows"] = int(len(label))
        blk["n_pos"] = int(label.sum())
        out["sequences"][f.stem] = blk
        line = "  ".join(f"{r}: P{blk[r]['precision']:.2f}/R{blk[r]['recall']:.2f}"
                         for r in ("I", "S", "P", "C"))
        print(f"{f.stem:24s} {line}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
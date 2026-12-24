"""Side-by-side AP on identical candidate pairs: cosine, patch agreement, SuperGlue.

Reads the pair CSVs written by ``run_patch_verify.py`` and the per-pair scores
checkpointed by ``run_superglue_baseline.py``, then emits one table.  Every
column is computed on exactly the same rows, so the numbers are comparable
without any caveat about different candidate populations.

    python experiments/patch_verify/baselines/compare_table.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = ("Town05", "Town07", "KITTI07")   # Town03 has no true revisit pairs
COLMAP = {
    "cos": "cos",
    "patch": "frac090",
    "p90": "p90",
}


def ap(scores, labels):
    """Average precision with ties handled by the shared helper."""
    import sys

    root = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
    if root not in sys.path:
        sys.path.insert(0, root)
    from bilm import stats

    v = stats.average_precision(np.asarray(scores, dtype=np.float64),
                                np.asarray(labels))
    return None if not np.isfinite(v) else round(float(v), 4)


def read_pairs(path):
    cols = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                cols.setdefault(k, []).append(float(v))
    return {k: np.asarray(v) for k, v in cols.items()}


def main(argv=None):
    ap_ = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--pairs-dir",
                     default=os.path.join(os.path.dirname(HERE), "pairs"))
    ap_.add_argument("--parts-dir", default=os.path.join(HERE, "parts"))
    ap_.add_argument("--json", default=os.path.join(HERE, "results_compare.json"))
    ap_.add_argument("--md", default=os.path.join(HERE, "COMPARE.md"))
    args = ap_.parse_args(argv)

    rows = {}
    for seq in SERIES:
        pairs_p = os.path.join(args.pairs_dir, f"{seq}.csv")
        parts_p = os.path.join(args.parts_dir, f"{seq}.npz")
        if not (os.path.exists(pairs_p) and os.path.exists(parts_p)):
            print(f"  skip {seq}: missing pairs or SuperGlue scores")
            continue
        d = read_pairs(pairs_p)
        sg = np.load(parts_p)
        n = min(len(d["label"]), int(sg["done"]))
        lab = d["label"][:n]
        row = {
            "n_pairs": int(n),
            "n_pos": int(lab.sum()),
            "ap_cos": ap(d["cos"][:n], lab),
            "ap_patch": ap(d["frac090"][:n], lab),
            "ap_p90": ap(d["p90"][:n], lab),
            "ap_superglue_inliers": ap(sg["n_in"][:n], lab),
            "ap_superglue_ratio": ap(sg["ratio"][:n], lab),
            "ap_superglue_matches": ap(sg["n_match"][:n], lab),
        }
        rows[seq] = row
        print(f"  {seq}: " + " ".join(f"{k}={v}" for k, v in row.items() if k.startswith("ap_")))

    if not rows:
        print("nothing to compare yet")
        return 1

    macro = {}
    for key in ("ap_cos", "ap_patch", "ap_p90", "ap_superglue_inliers",
                "ap_superglue_ratio", "ap_superglue_matches"):
        vals = [r[key] for r in rows.values() if r[key] is not None]
        macro[key] = round(float(np.mean(vals)), 4) if vals else None

    out = {"sequences": rows, "macro": macro,
           "note": "AP on the same candidate rows for every column; macro is the "
                   "mean over sequences with at least one positive"}
    with open(args.json, "w") as fh:
        json.dump(out, fh, indent=2)

    lines = ["| sequence | pairs | pos | AP cos | AP patch | AP p90 | AP SG inliers | AP SG ratio |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for seq, r in rows.items():
        lines.append(f"| {seq} | {r['n_pairs']} | {r['n_pos']} | {r['ap_cos']} | "
                     f"{r['ap_patch']} | {r['ap_p90']} | {r['ap_superglue_inliers']} | "
                     f"{r['ap_superglue_ratio']} |")
    lines.append(f"| **macro** | | | **{macro['ap_cos']}** | **{macro['ap_patch']}** | "
                 f"**{macro['ap_p90']}** | **{macro['ap_superglue_inliers']}** | "
                 f"**{macro['ap_superglue_ratio']}** |")
    with open(args.md, "w") as fh:
        fh.write("# Verification on identical candidate pairs\n\n")
        fh.write("\n".join(lines) + "\n\n")
        fh.write("SuperGlue: SuperPoint(1024) + SuperGlue outdoor, 640 px long side, "
                 "USAC_MAGSAC fundamental matrix, 1.5 px, 1000 iterations.\n")
    print(f"wrote {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
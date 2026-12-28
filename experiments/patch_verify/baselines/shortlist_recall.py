"""Shortlist recall: how many positives survive keeping the top-k candidates.

The gate is not a verifier, it is a router.  What matters for a cascade is not
its AP over all candidates but how few candidates it must forward to a
learned verifier before the verifier sees (almost) every positive.  This
script measures exactly that, on the candidate rows shared by the patch
verifier and the SuperGlue baseline.  ``recall@k`` here is the mean over
queries of the fraction of that query's positives kept; it is not the
query-level top-1 hit rate reported in ``experiments/cascade`` (e.g. Town05
captures 5.1% of positives at k=1 while its cosine top-1 is a positive for
12 of 44 positive-bearing queries = 27.3%).

    python experiments/patch_verify/baselines/shortlist_recall.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = ("Town05", "Town07", "KITTI07")
SCORES = ("cos", "patch", "p90", "sg_inliers", "sg_ratio")


def read_csv(path):
    cols = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                cols.setdefault(k, []).append(float(v))
    return {k: np.asarray(v) for k, v in cols.items()}


def recall_at_k(score, label, qi, ks):
    """Mean over queries of the fraction of that query's positives kept."""
    out = {}
    queries = np.unique(qi).astype(int)
    order = np.argsort(qi, kind="stable")
    qi_s, sc, lb = qi[order].astype(int), score[order], label[order]
    bounds = np.searchsorted(qi_s, queries, side="left"), np.searchsorted(
        qi_s, queries, side="right")
    per_k = {k: [] for k in ks}
    for q, a, b in zip(queries, *bounds):
        s, l = sc[a:b], lb[a:b]
        if l.sum() == 0:
            continue
        rank = np.argsort(-s, kind="stable")
        for k in ks:
            keep = rank[:k]
            per_k[k].append(l[keep].sum() / l.sum())
    for k in ks:
        out[k] = round(float(np.mean(per_k[k])), 4) if per_k[k] else None
    return out


def main(argv=None):
    ap_ = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--pairs-dir",
                     default=os.path.join(os.path.dirname(HERE), "pairs"))
    ap_.add_argument("--parts-dir", default=os.path.join(HERE, "parts"))
    ap_.add_argument("--ks", default="1,2,3,5,10")
    ap_.add_argument("--json", default=os.path.join(HERE, "results_shortlist.json"))
    ap_.add_argument("--md", default=os.path.join(HERE, "SHORTLIST.md"))
    args = ap_.parse_args(argv)
    ks = [int(x) for x in args.ks.split(",")]

    table = {}
    for seq in SERIES:
        pairs_p = os.path.join(args.pairs_dir, f"{seq}.csv")
        parts_p = os.path.join(args.parts_dir, f"{seq}.npz")
        if not (os.path.exists(pairs_p) and os.path.exists(parts_p)):
            print(f"  skip {seq}")
            continue
        d = read_csv(pairs_p)
        sg = np.load(parts_p)
        n = min(len(d["label"]), int(sg["done"]))
        lab = d["label"][:n]
        qi = d["qi"][:n]
        scores = {
            "cos": d["cos"][:n],
            "patch": d["frac090"][:n],
            "p90": d["p90"][:n],
            "sg_inliers": sg["n_in"][:n].astype(float),
            "sg_ratio": sg["ratio"][:n].astype(float),
        }
        rows = {}
        for name, sc in scores.items():
            rows[name] = recall_at_k(sc, lab, qi, ks)
        # oracle: positives kept if we could pick perfectly -> 1.0 by construction
        avg_cand = round(float(n / len(np.unique(qi))), 2)
        table[seq] = {"n_pairs": int(n), "n_pos": int(lab.sum()),
                      "candidates_per_query": avg_cand, "recall": rows}
        print(f"  {seq}: cand/q={avg_cand} pos={int(lab.sum())}")
        for name, r in rows.items():
            print(f"     {name:12s} " + " ".join(f"R@{k}={r[k]}" for k in ks))

    with open(args.json, "w") as fh:
        json.dump({"ks": ks, "sequences": table}, fh, indent=2)

    hdr = "| seq | cand/q | " + " | ".join(f"{n} R@{k}" for n in SCORES for k in ks) + " |"
    lines = [hdr, "|" + " --- |" * (len(SCORES) * len(ks) + 2)]
    for seq, t in table.items():
        cells = [f"{t['recall'][n][k]}" for n in SCORES for k in ks]
        lines.append(f"| {seq} | {t['candidates_per_query']} | " + " | ".join(cells) + " |")
    with open(args.md, "w") as fh:
        fh.write("# Shortlist recall (mean, over queries with positives, of the fraction of each query's positives kept)\n\n")
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
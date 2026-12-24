"""End-to-end retrieval accuracy as a function of how many pairs get verified.

The gate proposes ten candidates per query; a verifier then picks one.  What the
system delivers at run time is therefore a curve, not a single number: if the
verifier is allowed to look at k of the ten proposals, what fraction of queries
end with a true place at rank one, and what does that cost?

Every point on the curve is computed from scores that already exist on disk --
the patch-verifier pair CSVs plus the SuperGlue checkpoints -- so the whole
figure is reproducible on a CPU in seconds, and no method is measured on a
different candidate population from another.

    python experiments/cascade/run_cascade_curve.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PATCH_DIR = os.path.join(ROOT, "experiments", "patch_verify")
SERIES = ("Town05", "Town07", "KITTI07")

# measured once, experiments/patch_verify/baselines/README.md
MS = 67.7          # Town07, 10 000 pairs / 677 s
GATE_MS_PER_QUERY = 1.7        # amortised cost of the patch/cosine front end


def read_csv(path):
    cols = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                cols.setdefault(k, []).append(float(v))
    return {k: np.asarray(v) for k, v in cols.items()}


def load_sequence(name, pairs_dir, parts_dir):
    pairs_p = os.path.join(pairs_dir, f"{name}.csv")
    parts_p = os.path.join(parts_dir, f"{name}.npz")
    if not (os.path.exists(pairs_p) and os.path.exists(parts_p)):
        return None
    d = read_csv(pairs_p)
    sg = np.load(parts_p)
    n = min(len(d["label"]), int(sg["done"]))
    return {
        "qi": d["qi"][:n].astype(int),
        "label": d["label"][:n].astype(int),
        "cos": d["cos"][:n],
        "patch": d["frac090"][:n],
        "sg": sg["n_in"][:n].astype(float),
    }


def by_query(seq):
    """Yield (cosine order, labels, patch, sg) for each query, grouped once."""
    order = np.argsort(seq["qi"], kind="stable")
    qi = seq["qi"][order]
    bounds = np.flatnonzero(np.diff(qi)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(qi)]])
    for a, b in zip(starts, ends):
        idx = order[a:b]
        yield idx, seq["label"][idx], seq["patch"][idx], seq["sg"][idx]


def curve(seqs, ks):
    """R@1 of each strategy at every verification budget."""
    acc = {k: {"cos2sg": [], "cos2patch": [], "cos_only": [], "patch_only": [],
               "sg_only": [], "oracle": []} for k in ks}
    n_queries = 0
    for seq in seqs:
        for idx, lab, patch, sg in by_query(seq):
            if lab.sum() == 0:
                continue
            n_queries += 1
            rank = np.argsort(-seq["cos"][idx], kind="stable")
            lab_r, patch_r, sg_r = lab[rank], patch[rank], sg[rank]
            for k in ks:
                head = slice(0, min(k, len(lab_r)))
                # cascade: the gate keeps its k best, the verifier picks one
                acc[k]["cos2sg"].append(float(lab_r[head][np.argmax(sg_r[head])]))
                acc[k]["cos2patch"].append(float(lab_r[head][np.argmax(patch_r[head])]))
                # single-score baselines on the same k proposals
                acc[k]["cos_only"].append(float(lab_r[head][np.argmax(-np.arange(len(lab_r[head])))]))
                acc[k]["patch_only"].append(float(lab_r[head][np.argmax(patch_r[head])]))
                acc[k]["sg_only"].append(float(lab_r[head][np.argmax(sg_r[head])]))
                acc[k]["oracle"].append(float(lab_r[head].max()))
    out = {}
    for k in ks:
        out[k] = {name: (round(float(np.mean(v)), 4) if v else None)
                  for name, v in acc[k].items()}
    return out, n_queries


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs-dir", default=os.path.join(PATCH_DIR, "pairs"))
    ap.add_argument("--parts-dir",
                    default=os.path.join(PATCH_DIR, "baselines", "parts"))
    ap.add_argument("--seqs", default=",".join(SERIES))
    ap.add_argument("--ks", default="1,2,3,5,10")
    ap.add_argument("--ms-per-pair", type=float, default=MS)
    ap.add_argument("--json", default=os.path.join(HERE, "results_cascade.json"))
    ap.add_argument("--md", default=os.path.join(HERE, "CASCADE.md"))
    ap.add_argument("--fig", default=os.path.join(ROOT, "paper", "fig",
                                                  "cascade_curve.pdf"))
    args = ap.parse_args(argv)
    ks = [int(x) for x in args.ks.split(",")]

    per_seq, pooled_seqs = {}, []
    for name in [x.strip() for x in args.seqs.split(",") if x.strip()]:
        seq = load_sequence(name, args.pairs_dir, args.parts_dir)
        if seq is None:
            print(f"  skip {name}")
            continue
        per_seq[name], nq = curve([seq], ks)
        pooled_seqs.append(seq)
        print(f"  {name}: {nq} queries with a positive")
        for k in ks:
            r = per_seq[name][k]
            print(f"     k={k:2d} cos->SG {r['cos2sg']:.3f}  cos->patch "
                  f"{r['cos2patch']:.3f}  cosine {r['cos_only']:.3f}  oracle {r['oracle']:.3f}")
    pooled, nq = curve(pooled_seqs, ks)
    print(f"  pooled: {nq} queries")
    for k in ks:
        r = pooled[k]
        print(f"     k={k:2d} cos->SG {r['cos2sg']:.3f}  cos->patch {r['cos2patch']:.3f}  "
              f"cosine {r['cos_only']:.3f}  patch {r['patch_only']:.3f}  SG {r['sg_only']:.3f}")

    out = {"per_sequence": per_seq, "pooled": pooled,
           "n_queries_pooled": nq,
           "cost_model": {"sg_ms_per_pair": args.ms_per_pair,
                          "gate_ms_per_query": GATE_MS_PER_QUERY,
                          "note": "verification latency is k x the per-pair figure plus the "
                                  "front end; the SuperGlue figure is measured, the gate "
                                  "figure is the amortised patch-verifier cost"}}
    with open(args.json, "w") as fh:
        json.dump(out, fh, indent=2)

    lines = ["| verified pairs per query | cost per query | cos -> SG | cos -> patch | cosine only |",
             "| --- | --- | --- | --- | --- |"]
    for k in ks:
        ms = k * args.ms_per_pair + GATE_MS_PER_QUERY
        lines.append(f"| {k} | {ms / 1000:.2f} s | {pooled[k]['cos2sg']:.3f} | "
                     f"{pooled[k]['cos2patch']:.3f} | {pooled[k]['cos_only']:.3f} |")
    with open(args.md, "w") as fh:
        fh.write("# Rank-one accuracy against verification budget (pooled, three sequences)\n\n")
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {args.md}")

    try:
        make_fig(ks, per_seq, pooled, args.fig, args.ms_per_pair)
        print(f"wrote {args.fig}")
    except Exception as exc:  # noqa: BLE001
        print(f"figure skipped: {exc}")
    return 0


def make_fig(ks, per_seq, pooled, path, ms_per_pair=MS):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
        "axes.linewidth": 0.6, "lines.linewidth": 1.1,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(3.4, 2.25))
    x = np.asarray(ks)
    series = [
        ("cos$\\rightarrow$SuperGlue", [pooled[k]["cos2sg"] for k in ks], "o", "-"),
        ("cos$\\rightarrow$patch", [pooled[k]["cos2patch"] for k in ks], "s", "-"),
        ("cosine only", [pooled[k]["cos_only"] for k in ks], "^", "-"),
        ("oracle in shortlist", [pooled[k]["oracle"] for k in ks], None, "--"),
    ]
    for label, y, marker, ls in series:
        ax.plot(x, np.asarray(y) * 100, ls, marker=marker, ms=3.2, label=label,
                lw=1.1 if marker else 0.8)
    ax.set_xlabel("pairs verified per query")
    ax.set_ylabel("rank-one accuracy (%)")
    ax.set_xticks(x)
    ax.set_ylim(58, 102)
    ax.grid(alpha=0.22, lw=0.4)
    ax.legend(frameon=False, fontsize=6.2, loc="lower right",
              handlelength=1.6, borderaxespad=0.2)
    ax.set_title(f"ten proposals cost {ms_per_pair * 10 / 1000:.2f} s per query",
                 fontsize=6.5, pad=3)
    fig.tight_layout(pad=0.2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
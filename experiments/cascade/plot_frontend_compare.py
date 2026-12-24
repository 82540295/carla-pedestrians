"""Plot the verification budget curve for two different front ends.

The point of the figure is that the *shape* of the trade-off survives a change
of front end: a stronger shortlist starts higher, and the learned verifier buys
less because there is less left to buy.

Inputs are the two cascade result files produced by ``run_cascade_curve.py``
(DINOv2-S shortlists and CosPlace shortlists on KITTI odometry 00/05/06).

Usage:
    python experiments/cascade/plot_frontend_compare.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[1] / "paper" / "fig" / "cascade_frontends.pdf"

RUNS = [
    ("results_cascade_kitti.json", "DINOv2-S shortlist", "#1f4e79", "-"),
    ("results_cascade_kitti_cosplace.json", "CosPlace shortlist", "#c0504d", "--"),
]


def main() -> int:
    series = []
    for fname, label, color, style in RUNS:
        p = HERE / fname
        if not p.exists():
            print(f"missing {fname}")
            return 1
        d = json.loads(p.read_text())
        ks = sorted(int(k) for k in d["pooled"])
        sgd = [d["pooled"][str(k)]["cos2sg"] * 100 for k in ks]
        pat = [d["pooled"][str(k)]["cos2patch"] * 100 for k in ks]
        cos = [d["pooled"][str(k)]["cos_only"] * 100 for k in ks]
        series.append((ks, sgd, pat, cos, label, color, style))

    fig, ax = plt.subplots(figsize=(3.4, 2.35), dpi=200)
    for ks, sgd, pat, cos, label, color, style in series:
        ax.plot(ks, sgd, marker="o", ms=3.2, lw=1.4, color=color, ls=style,
                label=f"{label}: cos$\\to$SG")
    ax.axhline(100.0, color="#bbbbbb", lw=0.8, ls="--", zorder=0)
    ax.set_xlabel("pairs verified per query")
    ax.set_ylabel("rank-one accuracy (%)")
    ax.set_xticks(ks)
    ax.set_ylim(93, 100.5)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=5.6, loc="lower right", frameon=False, handlelength=1.8,
              labelspacing=0.35)
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG)
    print("wrote", FIG)
    for ks, sgd, pat, cos, label, *_ in series:
        print(f"{label:24s} k=1 {sgd[0]:.1f} -> k={ks[-1]} {sgd[-1]:.1f} "
              f"(patch {pat[-1]:.1f}, cosine {cos[-1]:.1f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
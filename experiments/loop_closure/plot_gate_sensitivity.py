"""Plot the three threshold-sensitivity panels from results_gate_sensitivity.csv.

    python experiments/loop_closure/plot_gate_sensitivity.py

The curves are means over KITTI 00/05/06 and over the four CARLA towns; the
vertical dotted lines mark the deployed constants (0.94 cosine, 0.30 patch,
0.10 inlier share).  Recall is against all true edges in each sequence's
candidate population.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
LC = REPO / "experiments" / "loop_closure"
OUT = REPO / "paper" / "fig" / "gate_sensitivity.pdf"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#1f4e79"
RED = "#b03a2e"


def load_curves() -> dict[tuple[str, str], dict[str, np.ndarray]]:
    rows = list(csv.DictReader((LC / "results_gate_sensitivity.csv").open(newline="", encoding="utf-8")))
    acc: dict[tuple[str, str], dict[float, list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in rows:
        key = (r["panel"], r["group"])
        acc[key][float(r["threshold"])].append((float(r["precision"]), float(r["recall"])))
    out = {}
    for key, by_t in acc.items():
        ts = np.array(sorted(by_t))
        p = np.array([np.mean([v[0] for v in by_t[t]]) for t in ts])
        rc = np.array([np.mean([v[1] for v in by_t[t]]) for t in ts])
        out[key] = {"t": ts, "p": p, "r": rc}
    return out


def panel(ax, curves, key, deployed, title, xlabel):
    for group, color in (("KITTI", BLUE), ("CARLA", RED)):
        c = curves[(key, group)]
        ax.plot(c["t"], c["p"], color=color, lw=1.4, label=f"{group} precision")
        ax.plot(c["t"], c["r"], color=color, lw=1.2, ls="--", label=f"{group} recall")
    ax.axvline(deployed, color="0.35", lw=0.8, ls=":")
    ax.text(deployed, 1.02, f"{deployed:.2f}", ha="center", va="bottom", fontsize=5.8, color="0.25")
    ax.set_xlim(curves[(key, "KITTI")]["t"].min(), curves[(key, "KITTI")]["t"].max())
    ax.set_ylim(0.0, 1.04)
    ax.set_xlabel(xlabel, fontsize=6.4)
    ax.set_title(title, fontsize=6.9, pad=7)
    ax.tick_params(labelsize=5.9, length=2.2, pad=1.5)
    ax.grid(True, color="0.90", lw=0.5)


def main() -> int:
    curves = load_curves()
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 6.6,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(3, 1, figsize=(3.45, 4.25))
    fig.subplots_adjust(left=0.165, right=0.985, bottom=0.075, top=0.865, hspace=0.62)
    panel(axes[0], curves, "cosine", 0.94, "(a) Similarity gate", "cosine threshold")
    panel(axes[1], curves, "patch", 0.30, "(b) Patch gate after cosine+ORB", "patch-agreement threshold")
    panel(axes[2], curves, "inlier_share", 0.10, "(c) ORB inlier-share gate", "inlier-share threshold")
    axes[0].set_ylabel("precision / recall", fontsize=6.8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.56, 1.005),
        ncol=2, frameon=False, fontsize=5.8, handlelength=1.6, columnspacing=0.9,
        labelspacing=0.25,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    print({"out": str(OUT)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
import csv
from pathlib import Path

import numpy as np

REPO = Path(r"D:\bilm_tip\carla-pedestrians")
LC = REPO / "experiments" / "loop_closure"
PV = REPO / "experiments" / "patch_verify" / "pairs"
OUT = REPO / "paper" / "tables" / "gate_summary.tex"

rows = []


def add(name, npos, geo, pat=None):
    rows.append((name, npos, geo, pat))


# KITTI sequences: gate table already carries spec labels
for seq, label in (("00", "KITTI 00"), ("05", "KITTI 05"), ("06", "KITTI 06")):
    for r in csv.DictReader((LC / "results_gate_table.csv").open(newline="", encoding="utf-8")):
        if r["seq"] == seq and r["gate"] == "geo":
            add(label, int(r["positives"]),
                (float(r["precision"]), float(r["recall"])))

# CARLA towns scored under the same protocol
sat = list(csv.DictReader((LC / "results_patch_saturated.csv").open(newline="", encoding="utf-8")))
for town, label in (("Town03", "Town03"), ("Town05", "Town05"), ("Town10HD", "Town10HD")):
    g = next(r for r in sat if r["town"] == town and r["gate"] == "geo")
    p = next(r for r in sat if r["town"] == town and r["gate"] == "patch")
    add(label, int(g["positives"]),
        (float(g["precision"]), float(g["recall"])),
        (float(p["precision"]), float(p["recall"])))

# Town07 from the relabelled file
clean = list(csv.DictReader((PV / "Town07_clean.csv").open(newline="", encoding="utf-8")))
y = np.array([int(r["label"]) for r in clean])
inl = np.array([int(r["inliers"]) for r in clean])
mt = np.array([int(r["matches"]) for r in clean])
fr = np.array([float(r["frac090_new"]) for r in clean])
geo = (inl >= 10) & (inl / np.maximum(mt, 1) >= 0.10)
pat = fr >= 0.30
npos = int((y == 1).sum())


def pr(sel):
    n, tp = int(sel.sum()), int((sel & (y == 1)).sum())
    return tp / n, tp / npos


add("Town07", npos, pr(geo), pr(pat))

lines = []
for name, npos, geo, pat in rows:
    g = f"{geo[0] * 100:.2f} / {geo[1] * 100:.2f}"
    p = f"{pat[0] * 100:.2f} / {pat[1] * 100:.2f}" if pat else "--"
    lines.append(f"{name} & {npos} & {g} & {p} \\\\")

tex = "\n".join(lines)
(REPO / "paper" / "tables" / "gate_summary_rows.tex").write_text(tex + "\n", encoding="utf-8")
print(tex)
print("positives total:", sum(r[1] for r in rows))
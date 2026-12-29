"""Attach the mean-pooled DINOv2-S cosine to the moving-frame town pairs.

The moving-frame candidate files produced by ``resample_by_displacement.py``
store the geometric gate and patch agreement but not the scene-descriptor
cosine.  The patch tokens themselves are already cached under ``cache/``: the
Town07 cache is indexed by original frame number, while the other three are
indexed by the sorted frame list touched by their candidate file.  This script
re-derives the pooled cosine from those tokens and writes one full table per
town.

    python experiments/loop_closure/town_cosine.py [Town03 Town05 Town07 Town10HD]

The output CSVs are the inputs to ``gate_study.py``; they contain no new
labels or decisions, only the cosine column needed to evaluate the deployed
conjunction on the same rows.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
LC = REPO / "experiments" / "loop_closure"
CACHE = REPO / "cache"

# Town07's cache covers the whole sequence; the other caches cover only the
# frames touched by the corresponding candidate file.
SOURCES = {
    "Town03": ("results_resample_patch_Town03.csv", "resample_Town03.npy", False),
    "Town05": ("results_resample_patch_Town05.csv", "resample_Town05.npy", False),
    "Town07": ("results_resample_Town07.csv", "town07_patches.npy", True),
    "Town10HD": ("results_resample_patch_Town10HD.csv", "resample_Town10HD.npy", False),
}


def add_cosine(name: str) -> Path:
    src_name, cache_name, direct = SOURCES[name]
    src = LC / src_name
    rows = list(csv.DictReader(src.open(newline="", encoding="utf-8")))
    feats = np.load(CACHE / cache_name, mmap_mode="r")

    if direct:
        index = {int(r["qi"]): int(r["qi"]) for r in rows}
        index.update({int(r["cj"]): int(r["cj"]) for r in rows})
    else:
        need = sorted({int(r["qi"]) for r in rows} | {int(r["cj"]) for r in rows})
        if len(feats) != len(need):
            raise SystemExit(
                f"{cache_name}: {len(feats)} frames in cache, {len(need)} needed by {src_name}"
            )
        index = {frame: i for i, frame in enumerate(need)}

    pooled = {}
    for frame, i in index.items():
        v = feats[i].astype(np.float32).mean(axis=0)
        pooled[frame] = v / (np.linalg.norm(v) + 1e-9)

    dst = LC / f"results_resample_full_{name}.csv"
    fields = ["qi", "cj", "dist_m", "label", "matches", "inliers", "geo", "frac090", "cos"]
    with dst.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for r in rows:
            qi, cj = int(r["qi"]), int(r["cj"])
            cos = float(pooled[qi] @ pooled[cj])
            w.writerow([
                qi, cj, r["dist_m"], int(r["label"]),
                int(r["matches"]), int(r["inliers"]), int(r["geo"]),
                f"{float(r['frac090']):.9f}", f"{cos:.9f}",
            ])
    print(f"{name}: {len(rows)} rows -> {dst.name}")
    return dst


def main(argv: list[str] | None = None) -> int:
    names = argv or list(SOURCES)
    for name in names:
        add_cosine(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

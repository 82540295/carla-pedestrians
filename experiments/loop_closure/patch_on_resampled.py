"""Patch agreement on the displacement-sampled candidate sets.

The geometry numbers moved to a sampler that keeps only moving frames, because 57-60% of the
town frames are parked and the uniform sampler was scoring the same image twice. The patch
rows of the gate table were still computed on the old sampler, which would make the table
inconsistent in exactly the way the paper objects to. This encodes the frames the resampled
pairs touch, scores patch the same way (share of 1036 patches with cosine above 0.9,
threshold 0.30), and reports geometry, patch and both together per town.

    python experiments/loop_closure/patch_on_resampled.py [Town03 ...]
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "patch_verify"))
from run_patch_verify import encode  # noqa: E402

REPO = HERE.parents[1]
ROOT = REPO.parent / "data" / "frames" / "NLM_Repro_Assets_20261128" / "datasets"
MODEL = Path(r"D:\NLM_2026\dinov2-small")
CACHE = REPO / "cache"


def frames_of(d: Path):
    sub = d / "image_0"
    pats = sorted((sub if sub.exists() else d).glob("*.png"))
    return [p for p in pats if p.stem.replace("_", "").isdigit()]


def run(nm: str) -> None:
    src = HERE / f"results_resample_{nm}.csv"
    rows = list(csv.DictReader(src.open(newline="", encoding="utf-8")))
    d = ROOT / nm if (ROOT / nm).exists() else ROOT / f"{nm}Data_IMU_Fusion"
    imgs = frames_of(d)
    need = sorted({int(r["qi"]) for r in rows} | {int(r["cj"]) for r in rows})
    cache = CACHE / f"resample_{nm}.npy"
    if cache.exists():
        feats = np.load(cache, mmap_mode="r")
        assert len(feats) == len(need), f"{cache} holds {len(feats)} frames, need {len(need)}"
    else:
        print(f"{nm}: encoding {len(need)} frames", flush=True)
        _, feats = encode([str(imgs[k]) for k in need], str(MODEL), batch=16)
        np.save(cache, feats)
        feats = np.load(cache, mmap_mode="r")
    pos = {k: i for i, k in enumerate(need)}

    rec = []
    for t, r in enumerate(rows):
        i, j = int(r["qi"]), int(r["cj"])
        y = int(r["label"])
        a = feats[pos[i]].astype(np.float32)
        b = feats[pos[j]].astype(np.float32)
        a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-8
        b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-8
        frac = float(((a * b).sum(1) > 0.9).mean())
        rec.append((i, j, float(r["dist_m"]), y, int(r["matches"]), int(r["inliers"]),
                    int(r["geo"]), frac))
        if (t + 1) % 500 == 0:
            print(f"  {nm} {t + 1}/{len(rows)}", flush=True)

    out = HERE / f"results_resample_patch_{nm}.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["qi", "cj", "dist_m", "label", "matches", "inliers", "geo", "frac090"])
        w.writerows(rec)

    y = np.array([r[3] for r in rec])
    g = np.array([r[6] for r in rec], bool)
    p = np.array([r[7] for r in rec]) >= 0.30
    both = g & p
    npos = int((y == 1).sum())

    def pr(sel: np.ndarray) -> tuple[int, float, float]:
        k, tp = int(sel.sum()), int((sel & (y == 1)).sum())
        return k, tp / max(k, 1) * 100, tp / max(npos, 1) * 100

    kg, pg, rg = pr(g)
    kp, pp, rp = pr(p)
    kb, pb, rb = pr(both)
    print(f"{nm:9s} pairs {len(rec):5d} pos {npos:3d} | geo {kg:5d} {pg:6.2f}/{rg:6.2f} | "
          f"patch {kp:5d} {pp:6.2f}/{rp:6.2f} | both {kb:5d} {pb:6.2f}/{rb:6.2f} | "
          f"patch drops {int((g & ~p & (y == 1)).sum())} true, adds "
          f"{int((~g & p & (y == 1)).sum())} true", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["Town03", "Town05", "Town10HD"]:
        run(name)
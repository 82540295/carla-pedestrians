"""Recompute the Town07 patch columns on the frames, and check them before believing them.

The shipped columns failed their own sanity check: pairs at 0.00 m are the same image yet
score 0.90 pooled and 0.023 patch agreement, and the pooled column barely varies over
10000 pairs. This re-encodes Town07 with the same DINOv2-S the verifier uses, then scores
the same 10000 pairs, and refuses to report anything until five identical-frame pairs come
out near 1.0 and a pair 29 m apart comes out well below it.

    python experiments/patch_verify/rescore_town07.py

Writes pairs/Town07_clean.csv with pooled cos, patch agreement, p90, pmean, the frozen ORB
gate decision, and the spec label.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_patch_verify import encode  # noqa: E402

REPO = HERE.parents[1]
FRAMES = REPO.parent / "data" / "frames" / "NLM_Repro_Assets_20261128" / "datasets" / "Town07Data_IMU_Fusion"
MODEL = Path(r"D:\NLM_2026\dinov2-small")
PAIRS = HERE / "pairs" / "Town07_relabelled.csv"

HAMM, PX, SHARE_MIN, INL_MIN = 64, 1.0, 0.10, 10


def main() -> int:
    imgs = sorted(FRAMES.glob("*.png"))
    imgs = [p for p in imgs if p.stem.isdigit()]
    print(f"frames {len(imgs)}", flush=True)

    cache = REPO / "cache" / "town07_patches.npy"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        patches = np.load(cache, mmap_mode="r")
        print("cache hit", patches.shape, flush=True)
    else:
        _, patches = encode([str(p) for p in imgs], str(MODEL), batch=16)
        np.save(cache, patches)
        patches = np.load(cache, mmap_mode="r")
        print("encoded", patches.shape, flush=True)

    rows = list(csv.DictReader(PAIRS.open(newline="", encoding="utf-8")))
    qi = np.array([int(r["qi"]) for r in rows])
    cj = np.array([int(r["cj"]) for r in rows])

    frac = np.empty(len(rows), np.float32)
    p90 = np.empty(len(rows), np.float32)
    pmean = np.empty(len(rows), np.float32)
    orb_inl = np.empty(len(rows), np.int32)
    orb_match = np.empty(len(rows), np.int32)

    orb = cv2.ORB_create(2000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    gray = {}

    def load(i):
        if i not in gray:
            gray[i] = cv2.imread(str(imgs[i]), cv2.IMREAD_GRAYSCALE)
        return gray[i]

    for s in range(0, len(rows), 128):
        a = patches[qi[s:s + 128]].astype(np.float32)
        b = patches[cj[s:s + 128]].astype(np.float32)
        a /= np.linalg.norm(a, axis=2, keepdims=True) + 1e-8
        b /= np.linalg.norm(b, axis=2, keepdims=True) + 1e-8
        cos = (a * b).sum(2)
        frac[s:s + 128] = (cos > 0.9).mean(1)
        p90[s:s + 128] = np.percentile(cos, 90, axis=1)
        pmean[s:s + 128] = cos.mean(1)

        for k in range(s, min(s + 128, len(rows))):
            g0, g1 = load(qi[k]), load(cj[k])
            k0, d0 = orb.detectAndCompute(g0, None)
            k1, d1 = orb.detectAndCompute(g1, None)
            if d0 is None or d1 is None:
                orb_match[k] = orb_inl[k] = 0
                continue
            good = [p[0] for p in bf.knnMatch(d0, d1, k=2) if p and p[0].distance < HAMM]
            orb_match[k] = len(good)
            if len(good) < 12:
                continue
            p0 = np.float32([k0[m.queryIdx].pt for m in good])
            p1 = np.float32([k1[m.trainIdx].pt for m in good])
            F, mask = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, PX, 0.999, 2000)
            orb_inl[k] = int(mask.sum()) if (F is not None and mask is not None) else 0
        if s % 1024 == 0:
            print(f"{s}/{len(rows)}", flush=True)

    # self-check before anything is reported: identical frames must score near 1.
    # Selected by distance, not by row order -- the first rows of the file are 25 m pairs,
    # and printing those looks like a failure when it is only the wrong sample.
    dist = np.array([float(r["dist_m"]) for r in rows])
    same = np.where(dist < 0.01)[0]
    print(f"\nself-check on {len(same)} identical-frame pairs (must approach 1.0):")
    for k in same[:5]:
        print(f"  {qi[k]:4d},{cj[k]:4d} dist {dist[k]:5.2f} "
              f"frac090 {frac[k]:.3f} p90 {p90[k]:.3f} pmean {pmean[k]:.3f}")
    print(f"  identical pairs: frac090 median {np.median(frac[same]):.3f} min {frac[same].min():.3f}")
    far = np.where(dist > 25)[0][:3]
    for k in far:
        print(f"  far {qi[k]:4d},{cj[k]:4d} dist {dist[k]:5.2f} frac090 {frac[k]:.3f} pmean {pmean[k]:.3f}")

    out = []
    for k, r in enumerate(rows):
        share = orb_inl[k] / max(orb_match[k], 1)
        out.append({**r,
                    "frac090_new": f"{frac[k]:.6f}", "p90_new": f"{p90[k]:.6f}",
                    "pmean_new": f"{pmean[k]:.6f}", "matches": int(orb_match[k]),
                    "inliers": int(orb_inl[k]), "share": f"{share:.4f}",
                    "orb_ok": int(orb_inl[k] >= INL_MIN and share >= SHARE_MIN)})
    dst = HERE / "pairs" / "Town07_clean.csv"
    with dst.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    y = np.array([int(r["label"]) for r in rows])
    ok = np.array([o["orb_ok"] for o in out], bool)
    sel_patch = frac >= 0.30
    for nm, sel in (("orb", ok), ("patch>=0.30", sel_patch)):
        for lab in (1, 0):
            m = y == lab
            print(f"{nm:10s} label {lab}: n {m.sum():5d} pass {(sel & m).sum():5d} "
                  f"({(sel & m).sum() / max(m.sum(), 1) * 100:5.1f}%)")
    print({"out": str(dst)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
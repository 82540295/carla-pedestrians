"""What does patch actually buy on the saturated towns?

The saturation monitor says Town03, Town05 and Town10HD belong in the "geometry is blind
here" regime. That claim is only usable if switching to patch actually helps there, and so
far patch has been measured on Town07 alone. This runs the same candidate protocol as
saturation_test.py -- the sampling block is copied verbatim so the pairs match -- encodes
only the frames those pairs touch, and reports precision and recall for geometry, patch,
and both together.

    python experiments/loop_closure/patch_on_saturated.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "patch_verify"))
from run_patch_verify import encode  # noqa: E402

REPO = HERE.parents[1]
ROOT = REPO.parent / "data" / "frames" / "NLM_Repro_Assets_20261128" / "datasets"
MODEL = Path(r"D:\NLM_2026\dinov2-small")
OUT = HERE / "results_patch_saturated.csv"

STRIDE, GAP_MIN, GAP_MAX, NSAMP, SEED = 5, 5, 900, 3000, 0
NEAR, FAR, YAW_MAX = 5.0, 20.0, 60.0
HAMM, PX, SHARE_MIN, INL_MIN = 64, 1.0, 0.10, 10
TOWNS = ("Town03", "Town05", "Town10HD")


def frames_of(d: Path):
    sub = d / "image_0"
    pats = sorted((sub if sub.exists() else d).glob("*.png"))
    return [p for p in pats if p.stem.replace("_", "").isdigit()]


def sample_pairs(n: int):
    """Identical to saturation_test.py; keep the two in sync or the numbers stop matching."""
    idx = np.arange(0, n, STRIDE)
    rng = np.random.default_rng(SEED)
    pairs = []
    while len(pairs) < NSAMP:
        a, b = rng.choice(len(idx), 2, replace=False)
        i, j = (idx[a], idx[b]) if a < b else (idx[b], idx[a])
        if GAP_MIN <= (j - i) // STRIDE <= GAP_MAX:
            pairs.append((int(i), int(j)))
    return pairs


def main() -> int:
    rows_out = []
    for town in TOWNS:
        d = ROOT / f"{town}Data_IMU_Fusion"
        imgs = frames_of(d)
        gt = np.genfromtxt(d / "ground_truth.txt", delimiter=",", names=True)
        xyz = np.stack([gt["pos_x"], gt["pos_y"], gt["pos_z"]], 1)
        yaw = gt["yaw"].astype(float)
        n = min(len(imgs), len(xyz))
        pairs = sample_pairs(n)

        need = sorted({k for p in pairs for k in p})
        cache = REPO / "cache" / f"patch_{town}.npy"
        cache.parent.mkdir(parents=True, exist_ok=True)
        if cache.exists():
            feats = np.load(cache, mmap_mode="r")
        else:
            _, feats = encode([str(imgs[k]) for k in need], str(MODEL), batch=16)
            np.save(cache, feats)
            feats = np.load(cache, mmap_mode="r")
        pos_in_cache = {k: i for i, k in enumerate(need)}

        orb = cv2.ORB_create(2000)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        gray = {}
        rec = []
        for i, j in pairs:
            dist = float(np.linalg.norm(xyz[i] - xyz[j]))
            dyaw = abs(np.degrees(np.arctan2(np.sin(yaw[j] - yaw[i]), np.cos(yaw[j] - yaw[i]))))
            y = 1 if (dist < NEAR and dyaw < YAW_MAX) else (0 if dist > FAR else -1)
            if y < 0:
                continue
            for k in (i, j):
                if k not in gray:
                    gray[k] = cv2.imread(str(imgs[k]), cv2.IMREAD_GRAYSCALE)
            a = feats[pos_in_cache[i]].astype(np.float32)
            b = feats[pos_in_cache[j]].astype(np.float32)
            a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-8
            b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-8
            frac = float(((a * b).sum(1) > 0.9).mean())

            k0, d0 = orb.detectAndCompute(gray[i], None)
            k1, d1 = orb.detectAndCompute(gray[j], None)
            inl = nm = 0
            if d0 is not None and d1 is not None:
                good = [p[0] for p in bf.knnMatch(d0, d1, k=2) if p and p[0].distance < HAMM]
                nm = len(good)
                if len(good) >= 12:
                    p0 = np.float32([k0[m.queryIdx].pt for m in good])
                    p1 = np.float32([k1[m.trainIdx].pt for m in good])
                    F, mask = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, PX, 0.999, 2000)
                    inl = int(mask.sum()) if (F is not None and mask is not None) else 0
            geo = inl >= INL_MIN and inl / max(nm, 1) >= SHARE_MIN
            rec.append((y, geo, frac >= 0.30, frac))

        y = np.array([r[0] for r in rec])
        geo = np.array([r[1] for r in rec], bool)
        pat = np.array([r[2] for r in rec], bool)
        npos = int((y == 1).sum())

        def stat(sel):
            k, tp = int(sel.sum()), int((sel & (y == 1)).sum())
            return k, tp, (tp / k if k else 0.0), (tp / max(npos, 1))

        for nm, sel in (("geo", geo), ("patch", pat), ("geo&patch", geo & pat), ("geo|patch", geo | pat)):
            k, tp, p, r = stat(sel)
            print(f"{town:9s} {nm:10s} acc {k:5d} tp {tp:4d} P {p * 100:6.2f}% R {r * 100:6.2f}%", flush=True)
            rows_out.append((town, nm, len(rec), npos, k, tp, p, r))

    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["town", "gate", "pairs", "positives", "accepted", "true_accept", "precision", "recall"])
        for r in rows_out:
            w.writerow([r[0], r[1], r[2], r[3], r[4], r[5], f"{r[6]:.4f}", f"{r[7]:.4f}"])
    print({"out": str(OUT)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
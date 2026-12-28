"""Candidate set drawn from frames that are actually moving.

The canonical sampler in saturation_test.py draws pairs uniformly over frame indices. In these
CARLA sequences 57-60% of frames sit within 2 cm of the previous one, so that sampler fills
the set with the same image twice and every acceptance statistic is dominated by duplicates.
This keeps the protocol identical -- stride 5, gap 5..900, 3000 pairs, seed 0, same ORB and
patch rules -- and changes one thing: both endpoints must be moving, meaning the vehicle
covers at least ACTIVE_M metres over +-ACTIVE_W frames around that frame.

    python experiments/loop_closure/resample_by_displacement.py [Town07 ...]
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent / "data" / "frames" / "NLM_Repro_Assets_20261128" / "datasets"
CACHE = REPO / "cache"
OUTDIR = REPO / "experiments" / "loop_closure"

STRIDE, GAP_MIN, GAP_MAX, NSAMP, SEED = 5, 5, 900, 3000, 0
NEAR, FAR, YAW_MAX = 5.0, 20.0, 60.0
HAMM, PX, SHARE_MIN, INL_MIN = 64, 1.0, 0.10, 10
ACTIVE_W, ACTIVE_M = 25, 1.0
PATCH_MAX = 3000


def frames_of(d: Path):
    sub = d / "image_0"
    pats = sorted((sub if sub.exists() else d).glob("*.png"))
    return [p for p in pats if p.stem.replace("_", "").isdigit()]


def gt_of(d: Path):
    gt = np.genfromtxt(d / "ground_truth.txt", delimiter=",", names=True)
    return np.stack([gt["pos_x"], gt["pos_y"], gt["pos_z"]], 1), gt["yaw"].astype(float)


def active_mask(xyz: np.ndarray) -> np.ndarray:
    n = len(xyz)
    hi = np.minimum(np.arange(n) + ACTIVE_W, n - 1)
    lo = np.maximum(np.arange(n) - ACTIVE_W, 0)
    return np.linalg.norm(xyz[hi] - xyz[lo], axis=1) >= ACTIVE_M


def run(nm: str) -> dict:
    d = ROOT / nm if (ROOT / nm).exists() else ROOT / f"{nm}Data_IMU_Fusion"
    imgs, (xyz, yaw) = frames_of(d), gt_of(d)
    n = min(len(imgs), len(xyz))
    act = active_mask(xyz[:n])
    idx = np.arange(0, n, STRIDE)
    idx = idx[act[idx]]
    rng = np.random.default_rng(SEED)
    pairs, guard = [], 0
    while len(pairs) < NSAMP and guard < NSAMP * 400:
        guard += 1
        a, b = rng.choice(len(idx), 2, replace=False)
        i, j = (idx[a], idx[b]) if a < b else (idx[b], idx[a])
        if GAP_MIN <= (j - i) // STRIDE <= GAP_MAX:
            pairs.append((int(i), int(j)))
    print(f"{nm}: moving frames {int(act.sum())}/{n}, {len(pairs)} pairs", flush=True)

    feats = None
    fc = CACHE / "town07_patches.npy"
    if nm == "Town07" and fc.exists():
        feats = np.load(fc, mmap_mode="r")

    orb, bf = cv2.ORB_create(2000), cv2.BFMatcher(cv2.NORM_HAMMING)
    gray, rec = {}, []
    for t, (i, j) in enumerate(pairs):
        dist = float(np.linalg.norm(xyz[i] - xyz[j]))
        dyaw = abs(np.degrees(np.arctan2(np.sin(yaw[j] - yaw[i]), np.cos(yaw[j] - yaw[i]))))
        y = 1 if (dist < NEAR and dyaw < YAW_MAX) else (0 if dist > FAR else -1)
        if y < 0:
            continue
        for k in (i, j):
            if k not in gray:
                gray[k] = cv2.imread(str(imgs[k]), cv2.IMREAD_GRAYSCALE)
        g0, g1 = gray[i], gray[j]
        nmatch = inl = 0
        if g0 is not None and g1 is not None:
            k0, d0 = orb.detectAndCompute(g0, None)
            k1, d1 = orb.detectAndCompute(g1, None)
            if d0 is not None and d1 is not None:
                good = [p[0] for p in bf.knnMatch(d0, d1, k=2) if p and p[0].distance < HAMM]
                nmatch = len(good)
                if len(good) >= 12:
                    p0 = np.float32([k0[m.queryIdx].pt for m in good])
                    p1 = np.float32([k1[m.trainIdx].pt for m in good])
                    F, mask = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, PX, 0.999, 2000)
                    inl = int(mask.sum()) if (F is not None and mask is not None) else 0
        geo = inl >= INL_MIN and inl / max(nmatch, 1) >= SHARE_MIN
        frac = float("nan")
        if feats is not None and t < PATCH_MAX:
            a = feats[i].astype(np.float32)
            b = feats[j].astype(np.float32)
            a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-8
            b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-8
            frac = float(((a * b).sum(1) > 0.9).mean())
        rec.append((i, j, dist, y, nmatch, inl, int(geo), frac))
        if (t + 1) % 500 == 0:
            print(f"  {nm} {t + 1}/{len(pairs)}", flush=True)

    out = OUTDIR / f"results_resample_{nm}.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["qi", "cj", "dist_m", "label", "matches", "inliers", "geo", "frac090"])
        w.writerows(rec)

    yv = np.array([r[3] for r in rec])
    gv = np.array([r[6] for r in rec], bool)
    fv = np.array([r[7] for r in rec], float)
    pv = fv >= 0.30
    npos = int((yv == 1).sum())
    acc, tp = int(gv.sum()), int((gv & (yv == 1)).sum())
    msg = (f"{nm:9s} pairs {len(rec):5d} pos {npos:4d} | geo acc {acc:5d} "
           f"({acc / max(len(rec), 1) * 100:5.1f}%) P {tp / max(acc, 1) * 100:6.2f}% "
           f"R {tp / max(npos, 1) * 100:6.2f}%")
    m = ~np.isnan(fv)
    if m.sum():
        pa = pv & m
        k, t2 = int(pa.sum()), int((pa & (yv == 1)).sum())
        msg += (f" | patch acc {k:4d}/{int(m.sum())} ({k / m.sum() * 100:5.1f}%) "
                f"P {t2 / max(k, 1) * 100:6.2f}% R {t2 / max(npos, 1) * 100:6.2f}%")
    print(msg, flush=True)
    return {"seq": nm, "msg": msg}


if __name__ == "__main__":
    names = sys.argv[1:] or ["Town07"]
    res = [run(nm) for nm in names]
    with (OUTDIR / "results_resample.csv").open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([("sequence", "summary")] + [(r["seq"], r["msg"]) for r in res])
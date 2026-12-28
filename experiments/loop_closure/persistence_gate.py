"""Are the false accepts in the saturated towns isolated in time, or clumped?

A true revisit keeps matching across several consecutive frames and to one place. An
aliasing hit is a one-off: the next frame matches somewhere else, or nowhere. If the false
accepts are mostly isolated, a persistence gate -- accept only when a pair has accepted
neighbours in both frame indices -- costs little recall and removes much of the error. If
they come in blocks, the gate cannot help and that is the method's boundary.

    python experiments/loop_closure/persistence_gate.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO.parent / "data" / "frames" / "NLM_Repro_Assets_20261128" / "datasets"

STRIDE, GAP_MIN, GAP_MAX, NSAMP, SEED = 5, 5, 900, 3000, 0
NEAR, FAR, YAW_MAX = 5.0, 20.0, 60.0
HAMM, PX, SHARE_MIN, INL_MIN = 64, 1.0, 0.10, 10
TOWNS = ("Town03", "Town05", "Town10HD")


def frames_of(d: Path):
    sub = d / "image_0"
    pats = sorted((sub if sub.exists() else d).glob("*.png"))
    return [p for p in pats if p.stem.replace("_", "").isdigit()]


def sample_pairs(n: int):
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
    out_rows = []
    for town in TOWNS:
        d = ROOT / f"{town}Data_IMU_Fusion"
        imgs = frames_of(d)
        gt = np.genfromtxt(d / "ground_truth.txt", delimiter=",", names=True)
        xyz = np.stack([gt["pos_x"], gt["pos_y"], gt["pos_z"]], 1)
        yaw = gt["yaw"].astype(float)
        pairs = sample_pairs(min(len(imgs), len(xyz)))

        need = sorted({k for p in pairs for k in p})
        feats = np.load(REPO / "cache" / f"patch_{town}.npy", mmap_mode="r")
        pos = {k: i for i, k in enumerate(need)}

        orb = cv2.ORB_create(2000)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        gray, rec = {}, []
        for i, j in pairs:
            dist = float(np.linalg.norm(xyz[i] - xyz[j]))
            dyaw = abs(np.degrees(np.arctan2(np.sin(yaw[j] - yaw[i]), np.cos(yaw[j] - yaw[i]))))
            y = 1 if (dist < NEAR and dyaw < YAW_MAX) else (0 if dist > FAR else -1)
            if y < 0:
                continue
            for k in (i, j):
                if k not in gray:
                    gray[k] = cv2.imread(str(imgs[k]), cv2.IMREAD_GRAYSCALE)
            a = feats[pos[i]].astype(np.float32)
            b = feats[pos[j]].astype(np.float32)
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
            rec.append((i, j, y, frac, inl, nm))

        y = np.array([r[2] for r in rec])
        frac = np.array([r[3] for r in rec])
        geo = np.array([r[4] >= INL_MIN and r[4] / max(r[5], 1) >= SHARE_MIN for r in rec])
        pat = frac >= 0.30
        qi = np.array([r[0] for r in rec])
        cj = np.array([r[1] for r in rec])
        npos = int((y == 1).sum())

        false_acc = pat & (y == 0)
        iso = 0
        for k in np.where(false_acc)[0]:
            nb = (np.abs(qi - qi[k]) <= 10) & (np.abs(cj - cj[k]) <= 10)
            nb[k] = False
            iso += int(nb.sum() == 0)
        print(f"\n{town}: patch accepts {int(pat.sum())}, of which false {int(false_acc.sum())}, "
              f"isolated within +-10 frames {iso}", flush=True)

        def stat(sel):
            n, tp = int(sel.sum()), int((sel & (y == 1)).sum())
            return n, tp, (tp / n if n else 0.0), (tp / max(npos, 1))

        n, tp, p, r = stat(pat)
        print(f"  patch alone      acc {n:4d} tp {tp:4d} P {p * 100:5.1f}% R {r * 100:5.1f}%")
        out_rows.append((town, "patch", npos, n, tp, p, r))
        for W, K in ((5, 2), (10, 2), (10, 3), (20, 3)):
            keep = np.zeros(len(rec), bool)
            for k in np.where(pat)[0]:
                nb = (np.abs(qi - qi[k]) <= W) & (np.abs(cj - cj[k]) <= W)
                keep[k] = nb.sum() >= K
            n, tp, p, r = stat(pat & keep)
            print(f"  +persist W={W:2d} k={K}  acc {n:4d} tp {tp:4d} P {p * 100:5.1f}% R {r * 100:5.1f}%")
            out_rows.append((town, f"patch+persist_W{W}_k{K}", npos, n, tp, p, r))

    dst = HERE / "results_persistence.csv"
    with dst.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["town", "gate", "positives", "accepted", "true_accept", "precision", "recall"])
        for t in out_rows:
            w.writerow([t[0], t[1], t[2], t[3], t[4], f"{t[5]:.4f}", f"{t[6]:.4f}"])
    print({"out": str(dst)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
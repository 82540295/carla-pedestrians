"""Test the persistence gate on a dense block instead of a sparse sample.

The previous run could not answer this: 3000 pairs drawn from half a million have almost no
neighbours even for true revisits, so "no neighbour" meant "not sampled", not "aliased".
Here the block is dense by construction -- six consecutive source frames against every
strided target frame -- so having a neighbour in (qi, cj) is informative.

The block is placed where ground truth says true revisits actually exist, chosen from
positions alone, before any image is read.

    python experiments/loop_closure/persistence_dense.py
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

STRIDE, GAP_MIN, GAP_MAX = 5, 5, 900
BLOCK = 6
NEAR, FAR, YAW_MAX = 5.0, 20.0, 60.0
HAMM, PX, SHARE_MIN, INL_MIN = 64, 1.0, 0.10, 10
TOWNS = ("Town03", "Town05", "Town10HD")


def frames_of(d: Path):
    sub = d / "image_0"
    pats = sorted((sub if sub.exists() else d).glob("*.png"))
    return [p for p in pats if p.stem.replace("_", "").isdigit()]


def labels_for(xyz, yaw, i, j):
    dist = float(np.linalg.norm(xyz[i] - xyz[j]))
    dyaw = abs(np.degrees(np.arctan2(np.sin(yaw[j] - yaw[i]), np.cos(yaw[j] - yaw[i]))))
    return dist, dyaw, (1 if (dist < NEAR and dyaw < YAW_MAX) else (0 if dist > FAR else -1))


def main() -> int:
    rows_out = []
    for town in TOWNS:
        d = ROOT / f"{town}Data_IMU_Fusion"
        imgs = frames_of(d)
        gt = np.genfromtxt(d / "ground_truth.txt", delimiter=",", names=True)
        xyz = np.stack([gt["pos_x"], gt["pos_y"], gt["pos_z"]], 1)
        yaw = gt["yaw"].astype(float)
        n = min(len(imgs), len(xyz))
        idx = np.arange(0, n, STRIDE)

        # place the block where revisits exist, from ground truth only
        counts = []
        for a, i in enumerate(idx):
            js = idx[a + GAP_MIN:]
            if len(js) == 0:
                continue
            js = js[(js - i) // STRIDE <= GAP_MAX]
            dd = np.linalg.norm(xyz[js] - xyz[i], axis=1)
            yy = np.abs(np.degrees(np.arctan2(np.sin(yaw[js] - yaw[i]), np.cos(yaw[js] - yaw[i]))))
            counts.append((int(((dd < NEAR) & (yy < YAW_MAX)).sum()), int(i)))
        counts.sort(reverse=True)
        start = counts[0][1]
        qis = [int(v) for v in idx if v >= start][:BLOCK]
        print(f"\n{town}: block qi {qis} planted at the densest revisit region "
              f"({counts[0][0]} true targets there)", flush=True)

        pairs = []
        for i in qis:
            for j in idx:
                if j <= i:
                    continue
                if GAP_MIN <= (j - i) // STRIDE <= GAP_MAX:
                    pairs.append((i, int(j)))
        need = sorted({k for p in pairs for k in p})
        del need  # patch is scored elsewhere; this block tests the persistence mechanism itself

        orb = cv2.ORB_create(2000)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        gray, rec = {}, []
        for i, j in pairs:
            dist, dyaw, y = labels_for(xyz, yaw, i, j)
            if y < 0:
                continue
            for k in (i, j):
                if k not in gray:
                    gray[k] = cv2.imread(str(imgs[k]), cv2.IMREAD_GRAYSCALE)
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
            rec.append((i, j, y, inl >= INL_MIN and inl / max(nm, 1) >= SHARE_MIN))
        print(f"  pairs {len(rec)}  positives {sum(r[2] == 1 for r in rec)}", flush=True)

        y = np.array([r[2] for r in rec])
        geo = np.array([r[3] for r in rec], bool)
        qi = np.array([r[0] for r in rec])
        cj = np.array([r[1] for r in rec])
        npos = int((y == 1).sum())

        def stat(sel):
            k, tp = int(sel.sum()), int((sel & (y == 1)).sum())
            return k, tp, (tp / k if k else 0.0), (tp / max(npos, 1))

        for nm, sel in (("geo", geo),):
            k, tp, p, r = stat(sel)
            print(f"  {nm:22s} acc {k:5d} tp {tp:4d} P {p * 100:6.2f}% R {r * 100:6.2f}%")
            rows_out.append((town, nm, npos, k, tp, p, r))
        for W, K in ((5, 2), (10, 2), (10, 3)):
            keep = np.zeros(len(rec), bool)
            for k in np.where(geo)[0]:
                nb = (np.abs(qi - qi[k]) <= W) & (np.abs(cj - cj[k]) <= W)
                keep[k] = nb.sum() >= K
            k, tp, p, r = stat(geo & keep)
            print(f"  geo+persist W={W:2d} k={K}  acc {k:5d} tp {tp:4d} P {p * 100:6.2f}% R {r * 100:6.2f}%")
            rows_out.append((town, f"geo+persist_W{W}_k{K}", npos, k, tp, p, r))

    dst = HERE / "results_persistence_dense.csv"
    with dst.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["town", "gate", "positives", "accepted", "true_accept", "precision", "recall"])
        for t in rows_out:
            w.writerow([t[0], t[1], t[2], t[3], t[4], f"{t[5]:.4f}", f"{t[6]:.4f}"])
    print({"out": str(dst)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
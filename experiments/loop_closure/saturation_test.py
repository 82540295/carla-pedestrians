"""Does gate saturation predict the blind regime on towns it was not tuned on?

The 55% acceptance rule was read off four sequences, one of them a CARLA town. That is not
enough to publish. This builds the same candidate protocol on every town available with
ground truth -- stride-5 frames, pairs sampled uniformly from an index gap window, fixed
seed -- so the acceptance rate means the same thing everywhere, then measures it against
precision on labels recomputed from ground truth under the spec.

    python experiments/loop_closure/saturation_test.py

If acceptance rate rises with precision falling, the monitor generalises; if the ordering
is flat or inverted, the 55% number was fitted to four sequences and has to be withdrawn.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent / "data" / "frames" / "NLM_Repro_Assets_20261128" / "datasets"
OUT = REPO / "experiments" / "loop_closure" / "results_saturation.csv"

STRIDE, GAP_MIN, GAP_MAX, NSAMP, SEED = 5, 5, 900, 3000, 0
NEAR, FAR, YAW_MAX = 5.0, 20.0, 60.0
HAMM, PX, SHARE_MIN, INL_MIN = 64, 1.0, 0.10, 10


def frames_of(d: Path):
    sub = d / "image_0"
    pats = sorted((sub if sub.exists() else d).glob("*.png"))
    return [p for p in pats if p.stem.replace("_", "").isdigit()]


def gt_of(d: Path):
    f = d / "ground_truth.txt"
    gt = np.genfromtxt(f, delimiter=",", names=True)
    xyz = np.stack([gt["pos_x"], gt["pos_y"], gt["pos_z"]], 1)
    return xyz, gt["yaw"].astype(float)


def main() -> int:
    names = [p.name.replace("Data_IMU_Fusion", "").replace("_IMU_Fusion", "")
             for p in sorted(ROOT.iterdir()) if p.is_dir()]
    rows_out = []
    for nm in names:
        d = ROOT / nm if (ROOT / nm).exists() else ROOT / f"{nm}Data_IMU_Fusion"
        if not d.exists():
            d = next(p for p in ROOT.iterdir() if p.name.startswith(nm))
        imgs = frames_of(d)
        xyz, yaw = gt_of(d)
        n = min(len(imgs), len(xyz))
        if n < 200:
            print(f"{nm}: too few frames ({n})", flush=True)
            continue
        idx = np.arange(0, n, STRIDE)
        rng = np.random.default_rng(SEED)
        pairs = []
        while len(pairs) < NSAMP:
            a, b = rng.choice(len(idx), 2, replace=False)
            i, j = (idx[a], idx[b]) if a < b else (idx[b], idx[a])
            if GAP_MIN <= (j - i) // STRIDE <= GAP_MAX:
                pairs.append((int(i), int(j)))

        orb = cv2.ORB_create(2000)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        cache = {}
        acc = lab = 0
        tp = npos = 0
        feats = []
        for i, j in pairs:
            for k in (i, j):
                if k not in cache:
                    cache[k] = cv2.imread(str(imgs[k]), cv2.IMREAD_GRAYSCALE)
            g0, g1 = cache[i], cache[j]
            dist = float(np.linalg.norm(xyz[i] - xyz[j]))
            dyaw = abs(np.degrees(np.arctan2(np.sin(yaw[j] - yaw[i]), np.cos(yaw[j] - yaw[i]))))
            y = 1 if (dist < NEAR and dyaw < YAW_MAX) else (0 if dist > FAR else -1)
            if g0 is None or g1 is None:
                continue
            k0, d0 = orb.detectAndCompute(g0, None)
            k1, d1 = orb.detectAndCompute(g1, None)
            ok = False
            nmatch = inl = 0
            if d0 is not None and d1 is not None:
                good = [p[0] for p in bf.knnMatch(d0, d1, k=2) if p and p[0].distance < HAMM]
                nmatch = len(good)
                if len(good) >= 12:
                    p0 = np.float32([k0[m.queryIdx].pt for m in good])
                    p1 = np.float32([k1[m.trainIdx].pt for m in good])
                    F, mask = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, PX, 0.999, 2000)
                    inl = int(mask.sum()) if (F is not None and mask is not None) else 0
                ok = inl >= INL_MIN and inl / max(nmatch, 1) >= SHARE_MIN
            feas = y >= 0
            if feas:
                lab += 1
                acc += int(ok)
                npos += int(y == 1)
                tp += int(ok and y == 1)
            feats.append((i, j, dist, y, nmatch, inl, int(ok)))

        p = tp / acc if acc else 0.0
        r = tp / npos if npos else 0.0
        print(f"{nm:18s} frames {n:5d} pairs {len(feats):5d} pos {npos:4d} "
              f"accept {acc / max(lab,1) * 100:5.1f}%  P {p * 100:5.1f}%  R {r * 100:5.1f}%",
              flush=True)
        rows_out.append((nm, n, len(feats), npos, acc / max(lab, 1), p, r))

    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sequence", "frames", "pairs", "positives", "accept_rate", "precision", "recall"])
        for t in rows_out:
            w.writerow([t[0], t[1], t[2], t[3], f"{t[4]:.4f}", f"{t[5]:.4f}", f"{t[6]:.4f}"])
    print({"out": str(OUT)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
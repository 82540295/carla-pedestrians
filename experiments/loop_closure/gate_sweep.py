"""Find one geometric gate that clears the bar on KITTI 00, then freeze it.

Four earlier attempts failed for four different reasons (share-based threshold that any
pair of matches could satisfy; an inlier count that true revisits could not reach at
160x120; a Lowe ratio that rejects near-identical frames by construction; an absolute
threshold that never fired). Each was tried on a different sequence, which made the
failures incomparable. This one measures per-pair features once on a single sequence and
sweeps the decision rule offline, so every candidate rule is scored on identical data.

    python experiments/loop_closure/gate_sweep.py --seq 00

Acceptance for the paper: recall >= 0.80 and precision >= 0.90 with the cosine gate at
0.94 fixed. If no rule clears it, the geometric gate as specified does not work on this
data and that is itself the finding.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
KITTI = REPO.parent / "data" / "kitti_odom" / "dataset" / "sequences"
PAIRS = REPO / "experiments" / "vpr_external" / "pairs_kitti"

HAMM = 64
PIXELS = (0.5, 1.0, 2.0)


def read(idx: int, seq: str):
    img = cv2.imread(str(KITTI / seq / "image_0" / f"{idx:06d}.png"), cv2.IMREAD_GRAYSCALE)
    return img


def features(a, b):
    orb = cv2.ORB_create(2000)
    k0, d0 = orb.detectAndCompute(a, None)
    k1, d1 = orb.detectAndCompute(b, None)
    if d0 is None or d1 is None or len(k0) < 20 or len(k1) < 20:
        return 0, {p: 0 for p in PIXELS}, 0.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = bf.knnMatch(d0, d1, k=2)
    good = [p[0] for p in pairs if p and p[0].distance < HAMM]
    if len(good) < 12:
        return len(good), {p: 0 for p in PIXELS}, 0.0
    p0 = np.float32([k0[m.queryIdx].pt for m in good])
    p1 = np.float32([k1[m.trainIdx].pt for m in good])
    out = {}
    for px in PIXELS:
        F, mask = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, px, 0.999, 2000)
        out[px] = int(mask.sum()) if (F is not None and mask is not None) else 0
    return len(good), out, out[PIXELS[0]] / max(len(good), 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--cos", type=float, default=0.94)
    a = ap.parse_args(argv)

    rows = [r for r in csv.DictReader((PAIRS / f"{a.seq}_metric.csv").open(newline="", encoding="utf-8"))
            if float(r["cos"]) >= a.cos]
    cache, out = {}, []
    for k, r in enumerate(rows):
        qi, cj = int(float(r["qi"])), int(float(r["cj"]))
        for i in (qi, cj):
            if i not in cache:
                cache[i] = read(i, a.seq)
        if cache[qi] is None or cache[cj] is None:
            continue
        nm, inl, share = features(cache[qi], cache[cj])
        out.append({"qi": qi, "cj": cj, "cos": float(r["cos"]), "frac090": float(r["frac090"]),
                    "label": int(float(r["label"])), "matches": nm,
                    "inl_05": inl[0.5], "inl_10": inl[1.0], "inl_20": inl[2.0]})
        if k % 200 == 0:
            print(f"{k}/{len(rows)}", flush=True)

    dst = REPO / "experiments" / "loop_closure" / f"results_gatefeat_{a.seq}.csv"
    with dst.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    y = np.array([r["label"] for r in out])
    npos = int(y.sum())
    print(f"candidates {len(out)}  positives {npos}")
    print("share   min_in  px    acc  tp   precision recall")
    best = None
    for px, share_min, min_in in itertools.product(PIXELS, (0.0, 0.2, 0.3, 0.5), (5, 10, 15, 20, 25, 30, 40, 60)):
        key = f"inl_{int(px*10):02d}"
        acc = np.array([(r[key] >= min_in) and (r[key] / max(r["matches"], 1) >= share_min)
                        for r in out])
        n, tp = int(acc.sum()), int((acc & (y == 1)).sum())
        if n == 0:
            continue
        prec, rec = tp / n, tp / max(npos, 1)
        if prec >= 0.90 and rec >= 0.80:
            if best is None or rec > best[3]:
                best = (px, share_min, min_in, rec, prec, n, tp)
            print(f"{share_min:5.1f} {min_in:7d} {px:4.1f} {n:6d} {tp:5d}   {prec*100:6.1f}% {rec*100:6.1f}%")
    print("best:", best)
    print({"out": str(dst)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
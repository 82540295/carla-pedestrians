"""Label-free saturation audit of the geometric gate on KITTI 00/05/06.

The geometric gate is evaluated without the similarity gate, exactly as in
``saturation_test.py``: ORB-2000, Hamming distance below 64, at least 12 good
matches, RANSAC fundamental matrix at 1.0 px, at least 10 inliers and inlier
share >= 0.10.  A fixed 500-pair draw per sequence is enough to locate the
low-acceptance regime (the towns sit at 51--93% and KITTI at a few percent);
the script writes the exact audit so the table does not quote a guessed value.

    python experiments/loop_closure/orb_saturation_sample.py [--n 500]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
PAIRS = REPO / "experiments" / "vpr_external" / "pairs_kitti"
OUT = REPO / "experiments" / "loop_closure" / "results_orb_saturation_kitti.csv"


def gate(a: np.ndarray, b: np.ndarray, orb, matcher) -> tuple[bool, int]:
    k0, d0 = orb.detectAndCompute(a, None)
    k1, d1 = orb.detectAndCompute(b, None)
    if d0 is None or d1 is None or len(k0) < 12 or len(k1) < 12:
        return False, 0
    pairs = matcher.knnMatch(d0, d1, k=2)
    good = [p[0] for p in pairs if p and p[0].distance < 64]
    if len(good) < 12:
        return False, 0
    p0 = np.float32([k0[m.queryIdx].pt for m in good])
    p1 = np.float32([k1[m.trainIdx].pt for m in good])
    F, mask = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, 1.0, 0.999, 2000)
    if F is None or mask is None:
        return False, 0
    inl = int(mask.sum())
    return bool(inl >= 10 and inl / max(len(good), 1) >= 0.10), inl


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--kitti-root",
        default=str(REPO.parent / "data" / "kitti_odom" / "dataset" / "sequences"),
    )
    a = ap.parse_args(argv)
    root = Path(a.kitti_root)
    orb = cv2.ORB_create(2000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    out = []
    for seq in ("00", "05", "06"):
        rows = list(csv.DictReader((PAIRS / f"{seq}_metric.csv").open(newline="", encoding="utf-8")))
        rng = np.random.default_rng(a.seed)
        sel = rng.choice(len(rows), size=min(a.n, len(rows)), replace=False)
        cache: dict[int, np.ndarray | None] = {}
        accepted = tp = npos = 0
        for k in sel:
            r = rows[int(k)]
            qi, cj = int(float(r["qi"])), int(float(r["cj"]))
            y = int(float(r["label"]))
            for i in (qi, cj):
                if i not in cache:
                    p = root / seq / "image_0" / f"{i:06d}.png"
                    cache[i] = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            g0, g1 = cache[qi], cache[cj]
            ok = False
            if g0 is not None and g1 is not None:
                ok, _ = gate(g0, g1, orb, matcher)
            accepted += int(ok)
            npos += y
            tp += int(ok and y == 1)
        n = int(len(sel))
        row = {
            "sequence": seq,
            "pairs": n,
            "positives": npos,
            "accepted": accepted,
            "true_accept": tp,
            "accept_rate": round(accepted / max(n, 1), 4),
            "precision": round(tp / max(accepted, 1), 4),
            "recall": round(tp / max(npos, 1), 4),
        }
        print(row, flush=True)
        out.append(row)

    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print({"out": str(OUT)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
"""Three arms on one candidate set: cosine, cosine+ORB, cosine+ORB+patch.

The claim the paper needs to defend is that the patch term is necessary. Three of our own
results point the other way when it is used as a ranker or a re-ranker (AP 0.354 against
0.386; 64.3% against 65.7%), so the only untested position is the one we actually claim:
filtering precision on a fixed cosine gate, and picking up where the geometric gate fails.
That position needs the missing arm, {cosine + ORB}.

    python experiments/loop_closure/three_arm.py --seq 00 --limit 600

Writes experiments/loop_closure/results_three_arm_<seq>.csv with one row per candidate:
cos, orb_inliers, orb_ok, patch, label. Acceptance is then a pure function of the row, so
the arms cannot drift apart between runs --- they are three thresholds over one table.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA = REPO.parent / "data" / "kitti_odom" / "dataset"
PAIRS = REPO / "experiments" / "vpr_external" / "pairs_kitti"


def read_gray(seq: str, idx: int) -> np.ndarray | None:
    p = DATA / "sequences" / seq / "image_0" / f"{idx:06d}.png"
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)


def orb_inliers(a: np.ndarray, b: np.ndarray, thresh_px: float = 1.0,
                iters: int = 500, min_inliers: int = 30) -> tuple[int, bool]:
    orb = cv2.ORB_create(1500)
    k0, d0 = orb.detectAndCompute(a, None)
    k1, d1 = orb.detectAndCompute(b, None)
    if d0 is None or d1 is None or len(k0) < 20 or len(k1) < 20:
        return 0, False
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ms = bf.match(d0, d1)
    if len(ms) < 15:
        return 0, False
    p0 = np.float32([k0[m.queryIdx].pt for m in ms])
    p1 = np.float32([k1[m.trainIdx].pt for m in ms])
    F, mask = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, thresh_px, 0.999, iters)
    if F is None or mask is None:
        return 0, False
    n = int(mask.sum())
    return n, n >= min_inliers


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--limit", type=int, default=0, help="0 = every candidate")
    ap.add_argument("--cos-gate", type=float, default=0.94)
    ap.add_argument("--patch-gate", type=float, default=0.30)
    a = ap.parse_args(argv)

    src = PAIRS / f"{a.seq}_metric.csv"
    rows = list(csv.DictReader(src.open(newline="", encoding="utf-8")))
    if a.limit:
        rows = rows[: a.limit]

    out = []
    cache: dict[int, np.ndarray | None] = {}
    for k, r in enumerate(rows):
        qi, cj = int(float(r["qi"])), int(float(r["cj"]))
        cos, frac = float(r["cos"]), float(r["frac090"])
        label = int(float(r["label"]))
        n_in, ok = 0, False
        if cos >= a.cos_gate:
            for i in (qi, cj):
                if i not in cache:
                    cache[i] = read_gray(a.seq, i)
            if cache[qi] is not None and cache[cj] is not None:
                n_in, ok = orb_inliers(cache[qi], cache[cj])
        out.append({"qi": qi, "cj": cj, "cos": cos, "frac090": frac,
                    "orb_inliers": n_in, "orb_ok": int(ok), "label": label})
        if k % 100 == 0:
            print(f"{k}/{len(rows)}", flush=True)

    dst = REPO / "experiments" / "loop_closure" / f"results_three_arm_{a.seq}.csv"
    with dst.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    def score(rule):
        acc = [r for r in out if rule(r)]
        tp = sum(1 for r in acc if r["label"] == 1)
        return len(acc), tp, (tp / len(acc) if acc else 0.0)

    print("arm                        accepted  true   precision")
    for name, rule in (
        ("cosine>=%.2f" % a.cos_gate, lambda r: r["cos"] >= a.cos_gate),
        ("cosine + ORB", lambda r: r["cos"] >= a.cos_gate and r["orb_ok"]),
        ("cosine + ORB + patch",
         lambda r: r["cos"] >= a.cos_gate and r["orb_ok"] and r["frac090"] >= a.patch_gate),
        ("cosine + patch (ours)",
         lambda r: r["cos"] >= a.cos_gate and r["frac090"] >= a.patch_gate),
    ):
        n, tp, p = score(rule)
        print(f"{name:26s} {n:8d} {tp:5d}   {p*100:5.1f}%")
    print({"rows": len(out), "out": str(dst)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
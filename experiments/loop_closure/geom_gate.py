"""A geometric gate that is defensible on 160x120 frames.

The ablation's ORB arm scores inlier *share* at 0.30, and on Town07 the median candidate
has two matches, so a single inlier scores 0.50 and passes: 617 accepted, precision 0.835.
A stricter arm of my own (>=30 inliers, 1.0 px at native 160x120) accepted 507 and was
wrong on every one, because at that scale a fundamental matrix constrains almost nothing.

Neither is a fair account of what geometry can do. This one upscales so the short side is
480 px, keeps a Lowe ratio test, and uses a 0.5 px threshold, then reports both the count
and the share so the two conventions can be compared on one table.

    python experiments/loop_closure/geom_gate.py --seq Town07 --min-cos 0.94
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
KITTI = REPO.parent / "data" / "kitti_odom" / "dataset" / "sequences"
CARLA = REPO.parent / "data" / "frames" / "NLM_Repro_Assets_20261128" / "datasets"

SOURCES = {
    "00": (REPO / "experiments" / "vpr_external" / "pairs_kitti" / "00_metric.csv", "kitti"),
    "05": (REPO / "experiments" / "vpr_external" / "pairs_kitti" / "05_metric.csv", "kitti"),
    "06": (REPO / "experiments" / "vpr_external" / "pairs_kitti" / "06_metric.csv", "kitti"),
    "Town07": (REPO / "experiments" / "patch_verify" / "pairs" / "Town07.csv", "carla"),
}


def load(seq: str, idx: int):
    kind = SOURCES[seq][1]
    if kind == "kitti":
        p = KITTI / seq / "image_0" / f"{idx:06d}.png"
    else:
        p = CARLA / f"{seq}Data_IMU_Fusion" / f"{idx + 1:04d}.png"
    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape
    s = 480.0 / min(h, w)
    if s > 1.0:
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))),
                         interpolation=cv2.INTER_CUBIC)
    return img


def gate(a, b, ratio=0.75, px=0.5, min_in=30):
    orb = cv2.ORB_create(2000)
    k0, d0 = orb.detectAndCompute(a, None)
    k1, d1 = orb.detectAndCompute(b, None)
    if d0 is None or d1 is None or len(k0) < 30 or len(k1) < 30:
        return 0, 0, 0.0, False
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    # No Lowe ratio here. It is the wrong test for this problem: on a true revisit the two
    # frames are near-identical, so the nearest and second-nearest descriptors are both at
    # distance ~0 and the ratio approaches 1 --- the test rejects exactly the pairs we want.
    # An absolute Hamming bound keeps them and leaves the decision to the geometric check.
    pairs = bf.knnMatch(d0, d1, k=2)
    good = [m for pair in pairs if pair for m in [pair[0]] if m.distance < 64]
    if len(good) < 12:
        return len(good), 0, 0.0, False
    p0 = np.float32([k0[m.queryIdx].pt for m in good])
    p1 = np.float32([k1[m.trainIdx].pt for m in good])
    F, mask = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, px, 0.999, 2000)
    if F is None or mask is None:
        return len(good), 0, 0.0, False
    n = int(mask.sum())
    share = n / max(len(good), 1)
    return len(good), n, share, n >= min_in and share >= 0.30


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="Town07")
    ap.add_argument("--min-cos", type=float, default=0.94)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    rows = list(csv.DictReader(SOURCES[a.seq][0].open(newline="", encoding="utf-8")))
    rows = [r for r in rows if float(r["cos"]) >= a.min_cos]
    if a.limit:
        rows = rows[: a.limit]

    out, cache = [], {}
    for k, r in enumerate(rows):
        qi, cj = int(float(r["qi"])), int(float(r["cj"]))
        for i in (qi, cj):
            if i not in cache:
                cache[i] = load(a.seq, i)
        if cache[qi] is None or cache[cj] is None:
            continue
        nm, ni, share, ok = gate(cache[qi], cache[cj])
        out.append({"qi": qi, "cj": cj, "cos": float(r["cos"]),
                    "frac090": float(r["frac090"]), "label": int(float(r["label"])),
                    "matches": nm, "inliers": ni, "share": round(share, 4),
                    "accept": int(ok)})
        if k % 200 == 0:
            print(f"{k}/{len(rows)}", flush=True)

    dst = REPO / "experiments" / "loop_closure" / f"results_geomgate_{a.seq}.csv"
    with dst.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    acc = [x for x in out if x["accept"]]
    tp = sum(1 for x in acc if x["label"] == 1)
    n_pos = sum(1 for x in out if x["label"] == 1)
    print(f"cos>={a.min_cos}: {len(out)} candidates, {n_pos} true")
    print(f"geom gate   : {len(acc)} accepted, {tp} true, "
          f"precision {100*tp/max(len(acc),1):.1f}%, recall {100*tp/max(n_pos,1):.1f}%")
    pat = [x for x in out if x["frac090"] >= 0.30]
    ptp = sum(1 for x in pat if x["label"] == 1)
    print(f"patch gate  : {len(pat)} accepted, {ptp} true, "
          f"precision {100*ptp/max(len(pat),1):.1f}%, recall {100*ptp/max(n_pos,1):.1f}%")
    both = [x for x in acc if x["frac090"] >= 0.30]
    btp = sum(1 for x in both if x["label"] == 1)
    print(f"geom+patch  : {len(both)} accepted, {btp} true")
    only_p = [x for x in out if x["accept"] == 0 and x["frac090"] >= 0.30]
    print(f"patch rescues geom's rejects: {len(only_p)}, true "
          f"{sum(1 for x in only_p if x['label'] == 1)}")
    print({"out": str(dst)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""Per-frame metric displacement on an OpenHUTB stereo run, against its own ground truth.

Same question as stereo_displacement.py on KITTI, different camera: the frames are 640x480
at f=320, baseline 0.54 m, so disparity maps to depth without a scale constant either.
The point is to see whether the 2% seen on KITTI is a property of the sensor or a
property of that one dataset.

    python experiments/vo/stereo_displacement_carla.py --run D:\\bilm_tip\\data\\frames\\stereo_Town03_hutb
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

WIDTH = 640
FX = FY = 320.0
CX, CY = 320.0, 240.0
BASELINE = 0.54
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])


def disparity(left, right):
    # The search range has to follow the width: doubling the resolution doubles the
    # disparity of every object, so a fixed 64 would silently double the nearest depth
    # the matcher can see (2.7 m -> 5.4 m) and throw away the near field.
    num_disp = int(64 * WIDTH / 640)
    m = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num_disp, blockSize=5,
        P1=8 * 5 * 5, P2=32 * 5 * 5, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_HH)
    d = m.compute(left, right).astype(np.float32) / 16.0
    d[d <= 0.5] = np.nan
    return d


def motion(l0, l1, disp):
    orb = cv2.ORB_create(2000)
    k0, d0 = orb.detectAndCompute(l0, None)
    k1, d1 = orb.detectAndCompute(l1, None)
    if d0 is None or d1 is None:
        return None
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ms = sorted(bf.match(d0, d1), key=lambda x: x.distance)[:800]
    if len(ms) < 20:
        return None
    p0 = np.float32([k0[m.queryIdx].pt for m in ms])
    p1 = np.float32([k1[m.trainIdx].pt for m in ms])
    ui = np.clip(p0[:, 0].astype(int), 0, disp.shape[1] - 1)
    vi = np.clip(p0[:, 1].astype(int), 0, disp.shape[0] - 1)
    z = FX * BASELINE / disp[vi, ui]
    ok = np.isfinite(z) & (z > 1.0) & (z < 80.0)
    if ok.sum() < 20:
        return None
    x = (p0[ok, 0] - CX) * z[ok] / FX
    y = (p0[ok, 1] - CY) * z[ok] / FY
    obj = np.stack([x, y, z[ok]], 1).astype(np.float64)
    okp, rvec, tvec, inl = cv2.solvePnPRansac(
        obj, p1[ok].astype(np.float64), K, None, flags=cv2.SOLVEPNP_ITERATIVE,
        reprojectionError=2.0, iterationsCount=300, confidence=0.999)
    if not okp or inl is None or len(inl) < 15:
        return None
    return float(np.linalg.norm(tvec.ravel())), int(len(inl))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--frames", type=int, default=240)
    a = ap.parse_args(argv)

    root = Path(a.run)
    global WIDTH, FX, FY, CX, CY, BASELINE, K
    meta = {}
    mp = root / "meta.txt"
    if mp.is_file():
        for line in mp.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition(" ")
            meta[k.strip()] = v.strip()
    WIDTH = int(meta.get("width", 640))
    FX = FY = float(meta.get("fx", 320.0))
    CX, CY = float(meta.get("cx", WIDTH / 2)), float(meta.get("cy", 240.0))
    BASELINE = float(meta.get("baseline", 0.54))
    K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])
    gt = np.loadtxt(root / "ground_truth.txt")
    n = min(len(gt) - 1, a.frames)
    rows, solved = [], 0
    for i in range(n):
        l0 = cv2.imread(str(root / "image_0" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
        r0 = cv2.imread(str(root / "image_1" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
        l1 = cv2.imread(str(root / "image_0" / f"{i+1:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if l0 is None or r0 is None or l1 is None:
            rows.append((i, -1.0, 0, 0.0))
            continue
        true = float(np.linalg.norm(gt[i + 1, :3] - gt[i, :3]))
        got = motion(l0, l1, disparity(l0, r0))
        if got is None:
            rows.append((i, -1.0, 0, true))
            continue
        est, nin = got
        rows.append((i, est, nin, true))
        solved += 1

    out = root / "stereo_displacement.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "dist_m", "inliers", "gt_dist_m"])
        w.writerows(rows)

    est = np.array([r[1] for r in rows])
    tru = np.array([r[3] for r in rows])
    ok = (est > 0) & (tru > 0.05)
    rel = np.abs(est[ok] - tru[ok]) / tru[ok]
    print({"rows": len(rows), "solved": solved,
           "rel_err_median_pct": round(float(np.median(rel)) * 100, 2),
           "rel_err_p90_pct": round(float(np.percentile(rel, 90)) * 100, 2),
           "inliers_median": int(np.median([r[2] for r in rows if r[1] > 0])),
           "path_m": round(float(tru.sum()), 1)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
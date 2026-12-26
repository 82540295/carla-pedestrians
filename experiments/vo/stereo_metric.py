"""Measure what a stereo pair buys on the dorsal side: metric translation.

The monocular core has to carry a log-scale state because a single camera leaves
the scale of every translation unobservable. A rectified pair does not: disparity
gives depth in metres, so the translation between two frames can be solved
directly. This script measures that, frame to frame, against KITTI ground truth,
so the claim "the scale state can be deleted" rests on a number.

    python experiments/vo/stereo_metric.py --seq 00 --frames 400
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA = REPO.parent / "data" / "kitti_odom" / "dataset"

# KITTI odometry, rectified, 1241x376 originals; same crop as run_stereo_vo.py
S = 640 / 1241
FX = FY = 718.856 * S
CX, CY = 607.193 * S, 185.216 * S
BASELINE = 0.54
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])


def load_gt(seq: str) -> np.ndarray:
    return np.loadtxt(DATA / "poses" / f"{seq}.txt").reshape(-1, 3, 4)


def read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"missing {path}")
    h, w = img.shape
    img = cv2.resize(img, (640, int(round(h * S))))
    return img


def disparity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    matcher = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=64, blockSize=5,
        P1=8 * 5 * 5, P2=32 * 5 * 5, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_HH,
    )
    d = matcher.compute(left, right).astype(np.float32) / 16.0
    d[d <= 0.5] = np.nan
    return d


def metric_motion(left0, left1, disp, mask=None):
    """Translation from frame 0 to 1 in metres, from disparity depth at frame 0."""
    orb = cv2.ORB_create(2000)
    k0, d0 = orb.detectAndCompute(left0, None)
    k1, d1 = orb.detectAndCompute(left1, None)
    if d0 is None or d1 is None:
        return None
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    m = sorted(bf.match(d0, d1), key=lambda x: x.distance)[:800]
    if len(m) < 20:
        return None
    pts0 = np.float32([k0[x.queryIdx].pt for x in m])
    pts1 = np.float32([k1[x.trainIdx].pt for x in m])
    ui = np.clip(pts0[:, 0].astype(int), 0, disp.shape[1] - 1)
    vi = np.clip(pts0[:, 1].astype(int), 0, disp.shape[0] - 1)
    z = FX * BASELINE / disp[vi, ui]
    ok = np.isfinite(z) & (z > 1.0) & (z < 80.0)
    if ok.sum() < 20:
        return None
    x = (pts0[ok, 0] - CX) * z[ok] / FX
    y = (pts0[ok, 1] - CY) * z[ok] / FY
    obj = np.stack([x, y, z[ok]], 1).astype(np.float64)
    img = pts1[ok].astype(np.float64)
    okp, rvec, tvec, inl = cv2.solvePnPRansac(
        obj, img, K, None, flags=cv2.SOLVEPNP_ITERATIVE,
        reprojectionError=2.0, iterationsCount=300, confidence=0.999)
    if not okp or inl is None or len(inl) < 15:
        return None
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, tvec.ravel()
    return T, int(len(inl))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--stride", type=int, default=5, help="use every Nth frame pair")
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    gt = load_gt(a.seq)
    seq_dir = DATA / "sequences" / a.seq
    idxs = list(range(0, min(len(gt) - 1, a.frames * a.stride), a.stride))

    ratios, errs, inls = [], [], []
    for i, t in enumerate(idxs[:-1]):
        l0 = read_gray(seq_dir / "image_0" / f"{t:06d}.png")
        r0 = read_gray(seq_dir / "image_1" / f"{t:06d}.png")
        l1 = read_gray(seq_dir / "image_0" / f"{idxs[i + 1]:06d}.png")
        d = disparity(l0, r0)
        got = metric_motion(l0, l1, d)
        if got is None:
            continue
        T, n_in = got
        est = np.linalg.norm(T[:3, 3])
        G0, G1 = gt[t], gt[idxs[i + 1]]
        true = np.linalg.norm((G1 - G0)[:3, 3])
        if true < 0.2:
            continue
        ratios.append(est / true)
        errs.append(abs(est - true))
        inls.append(n_in)

    if not ratios:
        print("no usable pairs")
        return 1
    ratios = np.array(ratios)
    errs = np.array(errs)
    out = {
        "seq": a.seq,
        "pairs": int(len(ratios)),
        "scale_ratio_median": float(np.median(ratios)),
        "scale_ratio_iqr": float(np.subtract(*np.percentile(ratios, [75, 25]))),
        "scale_error_pct_median": float(np.median(np.abs(ratios - 1.0)) * 100),
        "translation_abs_err_median_m": float(np.median(errs)),
        "inliers_median": int(np.median(inls)),
    }
    print(out)
    if a.out:
        import json
        Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
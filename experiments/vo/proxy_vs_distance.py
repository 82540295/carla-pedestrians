"""Is the mono displacement proxy actually a distance? Correlate it with ground truth.

The core converts "how much the picture changed" into metres:

    transV = minDiffIntensityRot * ODO_TRANS_V_SCALE

where minDiffIntensityRot is the residual mean-abs difference of the column
brightness profile after the best horizontal alignment in +-26 px
(neuro/03_visual_odometry/visual_odometry_up.m:180). The constant differs per
dataset (KITTI 24, EuRoC 20, CARLA 30, high-speed preset 40), which is only
necessary if the proxy is not a distance. This measures that: same crop as the
core, proxy against the true per-frame displacement.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA = REPO.parent / "data" / "kitti_odom" / "dataset"
Y0, Y1 = 31, 90      # yaw_y_range in the core
X0, X1 = 16, 145     # yaw_x_range
MAX_SHIFT = 26       # compare_segments search range


def profile(img: np.ndarray) -> np.ndarray:
    band = img[Y0:Y1, X0:X1].astype(np.float64)
    s = band.sum(0)
    return s / max(s.mean(), 1e-9)


def min_diff(p_prev: np.ndarray, p_now: np.ndarray) -> float:
    best = np.inf
    n = len(p_prev)
    for sh in range(-MAX_SHIFT, MAX_SHIFT + 1):
        if sh >= 0:
            a, b = p_prev[sh:], p_now[: n - sh]
        else:
            a, b = p_prev[: n + sh], p_now[-sh:]
        if len(a) < 20:
            continue
        d = float(np.mean(np.abs(a - b)))
        if d < best:
            best = d
    return best


def sweep(seq: str, stride: int, frames: int):
    gt = np.loadtxt(DATA / "poses" / f"{seq}.txt").reshape(-1, 3, 4)
    img_dir = DATA / "sequences" / seq / "image_0"
    rows = []
    prev = None
    prev_i = None
    for t in range(0, min(len(gt), frames * stride), stride):
        img = cv2.imread(str(img_dir / f"{t:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if img is None:
            break
        h, w = img.shape
        img = cv2.resize(img, (640, int(round(h * 640 / w))))
        p = profile(img)
        if prev is not None:
            proxy = min_diff(prev, p)
            true = float(np.linalg.norm((gt[t] - gt[prev_i])[:3, 3]))
            rows.append((t, proxy, true))
        prev, prev_i = p, t
    return rows


def report(seq: str, rows):
    proxy = np.array([r[1] for r in rows])
    true = np.array([r[2] for r in rows])
    keep = true > 0.05
    proxy, true = proxy[keep], true[keep]
    from scipy.stats import spearmanr
    sp = spearmanr(proxy, true)
    pear = np.corrcoef(proxy, true)[0, 1]
    # a single fitted constant, as the core uses one per dataset
    c = float((proxy @ true) / (proxy @ proxy))
    rel = np.abs(c * proxy - true) / true
    out = {
        "seq": seq,
        "pairs": int(len(true)),
        "spearman": round(float(sp.statistic), 3),
        "pearson": round(float(pear), 3),
        "fitted_constant": round(c, 1),
        "median_relative_error_pct": round(float(np.median(rel) * 100), 1),
        "proxy_p05_p95": [round(float(x), 4) for x in np.percentile(proxy, [5, 95])],
        "true_p05_p95_m": [round(float(x), 2) for x in np.percentile(true, [5, 95])],
    }
    print(out)
    return out


def main() -> int:
    results = {}
    for seq in ("00", "05"):
        rows = sweep(seq, stride=5, frames=200)
        results[seq] = report(seq, rows)
    out = REPO / "experiments" / "vo" / "results" / "proxy_vs_distance.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
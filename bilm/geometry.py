"""Trajectory alignment: Umeyama similarity (Sim(3)) and rigid (SE(3)) fits.

Reference equations (same as the KBS evaluation scripts, re-derived cleanly):

* Sim(3): ``est_aligned = s * (est @ R.T) + t`` minimising ``||est_aligned - gt||_F``.
* SE(3): the same with ``s = 1`` (Kabsch, no scale).
* Anchored Sim(3): the fit is computed on the first ``anchor`` frames only and applied
  to the whole trajectory. This is the "anchored full-Sim(3)" caliber used by the
  closed-loop benchmark.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

__all__ = [
    "path_length",
    "umeyama",
    "sim3_align",
    "se3_align",
    "anchored_sim3_align",
]


def path_length(points: np.ndarray) -> float:
    """Cumulative Euclidean arc length of a ``(N, D)`` polyline."""
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _truncate(est: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    est = np.asarray(est, dtype=float)
    gt = np.asarray(gt, dtype=float)
    n = min(len(est), len(gt))
    return est[:n], gt[:n]


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares similarity mapping ``src`` onto ``dst`` (Umeyama, 1991).

    Returns ``(R, t, s)`` such that ``s * (src @ R.T) + t`` approximates ``dst``.
    """
    src, dst = _truncate(src, dst)
    n = len(src)
    if n == 0:
        raise ValueError("empty trajectory")
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    cov = (dc.T @ sc) / n

    U, D, Vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        sign[2, 2] = -1.0
    R = U @ sign @ Vt

    if with_scale:
        var_s = float((sc ** 2).sum()) / n
        s = float((D * np.diag(sign)).sum() / var_s) if var_s > 0 else 1.0
    else:
        s = 1.0
    t = mu_d - s * (R @ mu_s)
    return R, t, s


def sim3_align(est: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, Dict[str, object]]:
    """Align ``est`` to ``gt`` with a full Sim(3) fit (scale allowed)."""
    est, gt = _truncate(est, gt)
    R, t, s = umeyama(est, gt, with_scale=True)
    aligned = s * (est @ R.T) + t
    return aligned, {"R": R, "t": t, "scale": s}


def se3_align(est: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, Dict[str, object]]:
    """Align ``est`` to ``gt`` with a rigid SE(3) fit (no scale)."""
    est, gt = _truncate(est, gt)
    R, t, _ = umeyama(est, gt, with_scale=False)
    aligned = est @ R.T + t
    return aligned, {"R": R, "t": t}


def anchored_sim3_align(
    est: np.ndarray, gt: np.ndarray, anchor: int = 100
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Sim(3) fitted on the first ``anchor`` frames and applied to the whole trajectory."""
    est, gt = _truncate(est, gt)
    k = min(anchor, len(est))
    R, t, s = umeyama(est[:k], gt[:k], with_scale=True)
    aligned = s * (est @ R.T) + t
    return aligned, {"R": R, "t": t, "scale": s}
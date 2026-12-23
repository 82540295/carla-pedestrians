"""Trajectory error metrics used in the BILM manuscript.

Definitions (matching the KBS evaluation scripts cell for cell):

``ATE RMSE``
    Root-mean-square Euclidean error after aligning the estimate to ground truth.
    Two alignment calibers are reported:
      * ``sim3`` -- full Sim(3) refit (shape-only upper bound, absorbs global scale);
      * ``se3``  -- rigid Kabsch alignment, no scale (tests metric-scale recovery).
``terminal drift``
    Terminal position error after alignment, divided by the ground-truth path length,
    in percent.

:func:`evaluate` returns the five fields stored per configuration in
``experiments/reference/se3_metrics.json``.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from . import geometry

__all__ = [
    "ate_rmse",
    "terminal_drift_pct",
    "sim3_metrics",
    "se3_metrics",
    "evaluate",
    "anchored_metrics",
]


def _errors(aligned: np.ndarray, gt: np.ndarray) -> np.ndarray:
    n = min(len(aligned), len(gt))
    return np.linalg.norm(aligned[:n] - gt[:n], axis=1)


def ate_rmse(aligned: np.ndarray, gt: np.ndarray) -> float:
    """RMSE of per-frame position error (after alignment)."""
    err = _errors(np.asarray(aligned, float), np.asarray(gt, float))
    return float(np.sqrt(np.mean(err ** 2)))


def terminal_drift_pct(aligned: np.ndarray, gt: np.ndarray, length: float | None = None) -> float:
    """Terminal error over ground-truth path length, in percent."""
    aligned = np.asarray(aligned, float)
    gt = np.asarray(gt, float)
    err = _errors(aligned, gt)
    if length is None:
        length = geometry.path_length(gt)
    if length <= 0:
        return float("nan")
    return float(err[-1] / length * 100.0)


def sim3_metrics(est: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Sim(3)-aligned ATE RMSE, terminal drift (%) and fitted scale."""
    aligned, info = geometry.sim3_align(est, gt)
    return {
        "rmse": ate_rmse(aligned, gt),
        "drift": terminal_drift_pct(aligned, gt),
        "scale": float(info["scale"]),
    }


def se3_metrics(est: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """SE(3)-rigid-aligned ATE RMSE and terminal drift (%)."""
    aligned, _ = geometry.se3_align(est, gt)
    return {
        "rmse": ate_rmse(aligned, gt),
        "drift": terminal_drift_pct(aligned, gt),
    }


def evaluate(est: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Both calibers under the field names of ``se3_metrics.json``."""
    s3 = se3_metrics(est, gt)
    sm = sim3_metrics(est, gt)
    return {
        "se3_rmse": s3["rmse"],
        "se3_drift": s3["drift"],
        "sim3_rmse": sm["rmse"],
        "sim3_drift": sm["drift"],
        "sim3_fitted_scale": sm["scale"],
    }


def anchored_metrics(est: np.ndarray, gt: np.ndarray, anchor: int = 100) -> Dict[str, float]:
    """Closed-loop benchmark caliber: Sim(3) fit on the first ``anchor`` frames only.

    Returns the terminal error in metres and the aligned RMSE in metres.
    """
    est = np.asarray(est, float)
    gt = np.asarray(gt, float)
    aligned, _ = geometry.anchored_sim3_align(est, gt, anchor=anchor)
    n = min(len(aligned), len(gt))
    terminal = float(np.linalg.norm(aligned[n - 1] - gt[n - 1]))
    rmse = ate_rmse(aligned, gt)
    return {"terminal": terminal, "rmse": rmse}
"""Loop-candidate verification rule and patch-agreement statistics.

The deployed loop gate accepts a candidate pair ``(t, j*)`` iff

    cosine(e_t, e_j*) >= tau                 (embedding similarity)
    streak(t, j*)     >= 15                  (persistence, frames)
    |dpsi|            <= 60 deg              (orientation gate)
    t - j*            >= 300                 (frame separation)
    EKF arc           >= 50 m                (arc separation, checked upstream)
    sum_i |c_i|       <= 35 m                (cumulative correction budget)
    ORB inliers       >= 10                  (geometric verification, when run)
    ORB inlier share  >= 0.10
    patch agreement   >= 0.30                (share of 1036 patch pairs above 0.9)

Constants are the deployed set of the manuscript (Table: "deployed loop-closure
gate set"). ``arc_min_m = 50`` is the minimum EKF-odometry arc separation between the
two frames before a candidate is considered at all. The 0.30 constant belongs to the
patch-agreement gate; the ORB inlier share threshold is 0.10.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

__all__ = [
    "LoopGate",
    "Candidate",
    "verdict",
    "cosine_similarity",
    "pool_patch_tokens",
    "patch_agreement",
    "raised_cosine_ramp",
    "orb_inlier_share",
    "orb_match_stats",
]

_EPS = 1e-12


@dataclass(frozen=True)
class LoopGate:
    """Deployed gate constants (frozen; swept once on the tuned sequences)."""

    tau: float = 0.94
    streak: int = 15
    max_heading_deg: float = 60.0
    min_separation: int = 300
    arc_min_m: float = 50.0
    budget_m: float = 35.0
    inlier_floor: float = 0.10


@dataclass(frozen=True)
class Candidate:
    """The fixed fields of one loop-candidate record."""

    similarity: float
    streak: int
    heading_diff_deg: float
    separation_frames: int
    cumulative_budget_m: float = 0.0
    inlier_share: Optional[float] = None  # None: geometric check not run


def verdict(candidate: Candidate, gate: LoopGate = LoopGate()) -> Tuple[bool, str]:
    """Apply the gate conjunction.

    Returns ``(accepted, reason)``; ``reason`` is ``"accept"`` or the name of the first
    failing gate (gate order: similarity, persistence, heading, separation, budget,
    geometry).
    """
    c = candidate
    if c.similarity < gate.tau:
        return False, "similarity"
    if c.streak < gate.streak:
        return False, "persistence"
    if abs(c.heading_diff_deg) > gate.max_heading_deg:
        return False, "heading"
    if c.separation_frames < gate.min_separation:
        return False, "separation"
    if c.cumulative_budget_m > gate.budget_m:
        return False, "budget"
    if c.inlier_share is not None and c.inlier_share < gate.inlier_floor:
        return False, "geometry"
    return True, "accept"


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors (``(D,)`` or ``(1, D)``)."""
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < _EPS:
        return 0.0
    return float(a @ b / denom)


def pool_patch_tokens(patches: np.ndarray, eps: float = _EPS) -> np.ndarray:
    """Mean-pool a ``(K, D)`` patch-token grid into a unit-norm scene descriptor."""
    patches = np.asarray(patches, dtype=float)
    if patches.ndim != 2:
        raise ValueError("patches must be a (K, D) array")
    desc = patches.mean(axis=0)
    norm = float(np.linalg.norm(desc))
    return desc / (norm + eps)


def patch_agreement(a: np.ndarray, b: np.ndarray, threshold: float = 0.9) -> float:
    """Share of patch pairs whose cosine similarity exceeds ``threshold``.

    ``a`` and ``b`` are ``(K, D)`` patch-token grids of two frames, row-aligned. This is
    the per-patch agreement statistic that separates genuine revisits from false edges
    (48.4% of patch pairs above 0.9 for true pairs against 2.0% for false candidates
    on the moving-frame Town07 population).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("patch grids must have the same (K, D) shape")
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + _EPS)
    bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + _EPS)
    cos = (an * bn).sum(axis=1)
    return float(np.mean(cos > threshold))


def raised_cosine_ramp(frames: np.ndarray, event_frame: int, width: int) -> np.ndarray:
    """Raised-cosine onset ``F_i(f)`` of the re-anchoring pulse (0 before, 1 after)."""
    frames = np.asarray(frames, dtype=float)
    if width <= 0:
        raise ValueError("width must be positive")
    phase = np.clip((frames - event_frame) / float(width), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * phase))


def orb_match_stats(
    img_a,
    img_b,
    features_a: Optional[Tuple[list, np.ndarray]] = None,
    features_b: Optional[Tuple[list, np.ndarray]] = None,
    nfeatures: int = 1000,
    ratio: float = 0.75,
    ransac_thresh: float = 3.0,
    min_matches: int = 8,
) -> Tuple[int, float]:
    """``(number of ratio-tested matches, RANSAC-homography inlier share)``.

    One implementation for every table that reports the geometric gate: the ablation
    (``experiments/ablation``) and the front-end transfer (``experiments/vpr_external``)
    both import this, so a pair of frames scores the same wherever it appears. Passing
    ``features_a``/``features_b`` as precomputed ``(keypoints, descriptors)`` skips
    detection; otherwise the frames (grayscale ``uint8``) are detected at
    ``nfeatures``.

    Returns ``(0, 0.0)`` when either frame yields no usable descriptor or fewer than
    ``min_matches`` ratio-tested matches survive --- the deployed gate reads a missing
    measurement as a refusal.
    """
    import cv2

    orb = cv2.ORB_create(nfeatures) if (features_a is None or features_b is None) else None

    def _feats(img, pre):
        if pre is not None:
            return pre
        kp, des = orb.detectAndCompute(img, None)
        return (list(kp) if kp is not None else []), des

    ka, da = _feats(img_a, features_a)
    kb, db = _feats(img_b, features_b)
    if da is None or db is None or len(ka) < min_matches or len(kb) < min_matches:
        return 0, 0.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn = bf.knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < min_matches:
        return len(good), 0.0
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
    if mask is None:
        return len(good), 0.0
    return len(good), float(mask.mean())


def orb_inlier_share(img_a, img_b, **kwargs) -> float:
    """Geometric-gate score alone (see :func:`orb_match_stats`)."""
    return orb_match_stats(img_a, img_b, **kwargs)[1]
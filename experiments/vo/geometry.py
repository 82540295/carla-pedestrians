"""Geometry helpers for the monocular VO, split out so they can be tested.

The failures in run_mono_vo2.py were invisible because the whole loop is one
function: no way to ask "does triangulation work at all" without also running
the matcher. These two functions are the parts worth testing, and the test in
tests/test_vo_geometry.py builds a scene whose answer is known by construction.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def project(K, pose, X):
    """pose: 4x4 camera-to-world; X: (N,3) world points. Returns (N,2) pixels."""
    R, t = pose[:3, :3], pose[:3, 3]
    Xc = (R.T @ (X - t).T).T
    uv = (K @ Xc.T).T
    return uv[:, :2] / uv[:, 2:3]


def triangulate_pair(K, pose1, pose2, kp1, kp2, min_parallax_deg=0.3,
                     max_reproj_px=4.0, depth_range=(0.2, 200.0)):
    """Triangulate matched pixels, keeping only geometrically sound points.

    Returns (points (M,3), keep_mask (N,)). Camera poses are 4x4 camera-to-world.
    """
    # cv2.triangulatePoints wants world->camera projection matrices, and the
    # poses handed in are camera->world, so invert before forming P = K[R|t].
    P1 = K @ np.linalg.inv(pose1)[:3]
    P2 = K @ np.linalg.inv(pose2)[:3]
    X = cv2.triangulatePoints(P1, P2, np.asarray(kp1, np.float64).T,
                              np.asarray(kp2, np.float64).T)
    w = X[3]
    ok = np.abs(w) > 1e-9
    Xw = np.full((X.shape[1], 3), np.nan)
    Xw[ok] = (X[:3, ok] / w[ok]).T

    keep = np.zeros(len(Xw), bool)
    for i, p in enumerate(Xw):
        if not np.isfinite(p).all():
            continue
        # depth is the z of the point in camera 1, not the world z: the returned
        # cloud is in world coordinates, where z is ride height and sits near zero
        Xc = pose1[:3, :3].T @ (p - pose1[:3, 3])
        if not (depth_range[0] < Xc[2] < depth_range[1]):
            continue
        rp = project(K, pose2, p[None])[0]
        if not np.isfinite(rp).all() or np.linalg.norm(rp - kp2[i]) > max_reproj_px:
            continue
        v1, v2 = p - pose1[:3, 3], p - pose2[:3, 3]
        c = v1 @ v2 / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-12)
        if math.degrees(math.acos(min(1.0, max(-1.0, c)))) < min_parallax_deg:
            continue
        keep[i] = True
    return Xw[keep], keep


def pose_from_points(K, obj, img_pts, reproj_px=4.0, min_inliers=10):
    """PnP. Returns (R, t, n_inliers) with world->camera convention, or None."""
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        np.asarray(obj, np.float64), np.asarray(img_pts, np.float64), K, None,
        flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError=reproj_px,
        iterationsCount=200, confidence=0.999)
    if not ok or inl is None or len(inl) < min_inliers:
        return None
    R, _ = cv2.Rodrigues(rvec)
    # solvePnP returns world->camera; convert to camera->world so every function
    # in this module speaks one convention.
    R_c2w = R.T
    t_c2w = -R.T @ tvec.ravel()
    return R_c2w, t_c2w, len(inl)


def sim3_ate(est, gt):
    """Root-mean-square error after the best similarity alignment, in gt units.

    Umeyama on centred point sets: svd of A^T B gives R with b ~ R a, so the
    aligned estimate is (A @ R.T) * scale. Applying R instead of R.T was an
    earlier bug here: it rotated the estimate the wrong way, which barely showed
    at a 2 degree alignment but inflated the error fivefold once the trajectory
    was bent enough to need a large correction.
    """
    A, B = est - est.mean(0), gt - gt.mean(0)
    U, S, Vt = np.linalg.svd(A.T @ B)
    d = np.sign(np.linalg.det(U @ Vt))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T      # rows: b ~ R a
    AR = A @ R.T
    sc = float((B * AR).sum() / max((AR ** 2).sum(), 1e-9))
    return float(np.sqrt((((sc * AR) - B) ** 2).sum(1).mean()))
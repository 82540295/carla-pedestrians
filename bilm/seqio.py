"""Loaders for the BILM sequence layout.

A sequence directory (e.g. ``Town05Data_IMU_Fusion/``) follows the layout released in
the frames-free reproduction bundle::

    ground_truth.txt                 timestamp,pos_x,pos_y,pos_z,roll,pitch,yaw[,vel_x,vel_y,vel_z]
    fusion_pose.txt                  EKF core trajectory   (pos_x,pos_y,pos_z)
    visual_odometry.txt              ORB monocular VO      (vo_x,vo_y,vo_z)
    aligned_imu.txt                  timestamp,accel_x..z,gyro_x..z
    slam_results/trajectories.mat    loop-line trajectory  (variable: exp_trajectory)
    slam_results/experiences.mat     experience-map records (NUM_EXPS, EXPERIENCES)
    slam_results_scale_nlm/...       full system (loop + scale)
    slam_results_orbonly/...         ORB-descriptor loop ablation

All loaders return ``None`` when the requested artifact is absent, so callers can
distinguish "missing from the bundle" from "empty".
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
import scipy.io as sio

from . import sequences

__all__ = [
    "read_pose_csv",
    "load_ground_truth",
    "load_fusion_pose",
    "load_visual_odometry",
    "load_mat_trajectory",
    "load_trajectory",
    "load_ekf_scale",
    "load_imu",
    "load_experience_stats",
    "load_loop_event_frames",
]


def read_pose_csv(path: str, columns=("pos_x", "pos_y", "pos_z")) -> Optional[np.ndarray]:
    """Read a CSV with a header row and return the requested 3-D columns as ``(N, 3)``."""
    if not os.path.exists(path):
        return None
    try:
        frame = pd.read_csv(path)
    except Exception:
        return None
    present = [c for c in columns if c in frame.columns]
    if len(present) != 3:
        return None
    return frame[present].to_numpy(dtype=float)


def load_ground_truth(sequence_dir: str) -> Optional[np.ndarray]:
    """Ground-truth positions ``(N, 3)`` in metres."""
    return read_pose_csv(os.path.join(sequence_dir, "ground_truth.txt"))


def load_fusion_pose(sequence_dir: str) -> Optional[np.ndarray]:
    """Ten-state EKF core trajectory (the ``EKF`` configuration)."""
    return read_pose_csv(os.path.join(sequence_dir, "fusion_pose.txt"))


def load_visual_odometry(sequence_dir: str) -> Optional[np.ndarray]:
    """ORB monocular visual odometry (the ``VO`` configuration)."""
    return read_pose_csv(
        os.path.join(sequence_dir, "visual_odometry.txt"), ("vo_x", "vo_y", "vo_z")
    )


def load_mat_trajectory(mat_path: str, variable: str = "exp_trajectory") -> Optional[np.ndarray]:
    """Load a ``(N, 3)`` trajectory array from a MATLAB ``.mat`` file."""
    if not os.path.exists(mat_path):
        return None
    try:
        return np.asarray(sio.loadmat(mat_path)[variable], dtype=float)
    except Exception:
        return None


def load_trajectory(sequence_dir: str, config: str) -> Optional[np.ndarray]:
    """Load a trajectory by configuration name (``VO``, ``EKF``, ``NLM-loopline``, ...).

    ``EKF+scale`` is not handled here because it lives outside the sequence directory;
    use :func:`load_ekf_scale` with the backup root.
    """
    if config == "VO":
        return load_visual_odometry(sequence_dir)
    if config == "EKF":
        return load_fusion_pose(sequence_dir)
    if config in sequences.TRAJECTORY_SUBDIRS:
        subdir, filename = sequences.TRAJECTORY_SUBDIRS[config]
        return load_mat_trajectory(os.path.join(sequence_dir, subdir, filename))
    raise KeyError(f"unknown or non-local configuration: {config!r}")


def load_ekf_scale(backup_root: str, short: str) -> Optional[np.ndarray]:
    """EKF+scale trajectory from ``<backup_root>/<short>/fp_head030.txt``."""
    return read_pose_csv(os.path.join(backup_root, short, "fp_head030.txt"))


def load_imu(sequence_dir: str) -> Optional[Dict[str, np.ndarray]]:
    """Aligned IMU stream: timestamp, 3-axis accelerometer and 3-axis gyroscope."""
    path = os.path.join(sequence_dir, "aligned_imu.txt")
    if not os.path.exists(path):
        return None
    frame = pd.read_csv(path)
    needed = ["timestamp", "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]
    if not all(c in frame.columns for c in needed):
        return None
    return {
        "timestamp": frame["timestamp"].to_numpy(dtype=float),
        "accel": frame[["accel_x", "accel_y", "accel_z"]].to_numpy(dtype=float),
        "gyro": frame[["gyro_x", "gyro_y", "gyro_z"]].to_numpy(dtype=float),
    }


def load_experience_stats(mat_path: str):
    """Summarise an ``experiences.mat`` file: node, template and loop-edge counts.

    Ported from the KBS check script (``neuro/kbs/run_all_checks.py::counts``) so that the
    released numbers for the five tuned sequences can be reproduced unchanged.
    """
    if not os.path.exists(mat_path):
        return None
    try:
        m = sio.loadmat(mat_path)
        num_exps = int(float(m["NUM_EXPS"].ravel()[0]))
        exp = m["EXPERIENCES"]
    except Exception:
        return None

    nvt = 0
    nloop = 0
    n_exp = exp.shape[1] if exp.ndim == 2 else exp.shape[0]
    for k in range(n_exp):
        e = exp[0, k] if exp.ndim == 2 else exp[k]
        if e.shape != ():
            e = e.ravel()[0]
        try:
            if int(float(np.atleast_1d(e["vt_id"]).ravel()[0])) > 0:
                nvt += 1
        except Exception:
            pass
        try:
            if int(float(np.atleast_1d(e["numlinks"]).ravel()[0])) > 0:
                links = e["links"]
                if links.shape != ():
                    links = np.atleast_1d(links)
                for j in range(len(links)):
                    link = links[j]
                    if link.shape != ():
                        link = link.ravel()[0]
                    eid = int(float(np.atleast_1d(link["exp_id"]).ravel()[0]))
                    if 1 <= eid <= k:
                        nloop += 1
        except Exception:
            pass
    return {"nodes": num_exps, "templates": nvt, "loop_edges": nloop}


def load_loop_event_frames(mat_path: str) -> Optional[np.ndarray]:
    """Distinct accepted loop-event frames from ``loop_constraint_events.mat``."""
    if not os.path.exists(mat_path):
        return None
    try:
        m = sio.loadmat(mat_path)
        events = np.atleast_2d(np.asarray(m["NLM_LOOP_EVENTS"], dtype=float))
        return np.unique(events[:, 0].astype(int))
    except Exception:
        return None
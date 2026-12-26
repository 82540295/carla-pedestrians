"""Monocular VO on KITTI, keyframe map, geometry from the tested module.

Why v3 exists: v2 failed because triangulation and PnP disagreed on the pose
convention (camera-to-world versus world-to-camera). That mismatch is now a unit
test in tests/test_vo_geometry.py, and this script calls exactly the functions
that test covers, so the tested code and the shipped code are the same code.

Map: one keyframe window; each keyframe owns the 3-D points triangulated when it
was created. PnP returns an absolute pose in the map frame, which removes the
relative-pose chaining that hid errors in v1/v2.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from geometry import pose_from_points, project, sim3_ate, triangulate_pair  # noqa: E402

REPO = HERE.parents[1]
SG = REPO.parent / "third_party" / "SuperGluePretrainedNetwork-master"
K = np.array([[517.3, 0, 320.0], [0, 516.5, 120.0], [0, 0, 1]])


def build(device, max_kp=1024):
    if str(SG) not in sys.path:
        sys.path.insert(0, str(SG))
    from models.matching import Matching
    cfg = {"superpoint": {"nms_radius": 4, "keypoint_threshold": 0.005, "max_keypoints": max_kp},
           "superglue": {"weights": "outdoor", "sinkhorn_iterations": 20, "match_threshold": 0.2},
           "device": device}
    return Matching(cfg).to(torch.device(device)).eval()


def prep(path, long_side=640):
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    s = long_side / max(h, w)
    sc = 640.0 / w
    if s < 1:
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(img.astype(np.float32) / 255.0)[None, None], sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--dataset", default=r"D:\bilm_tip\data\kitti_odom\dataset")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--kf-trans", type=float, default=1.0)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--out", default=str(HERE / "results_vo3.json"))
    args = ap.parse_args()

    files = sorted((Path(args.dataset) / "sequences" / args.seq / "image_0").glob("*.png"))
    n = args.frames or len(files)
    files = files[:n]
    gt = np.loadtxt(Path(args.dataset) / "poses" / f"{args.seq}.txt")[:n].reshape(-1, 3, 4)[:, :, 3]

    matcher = build(args.device)
    dev = torch.device(args.device)
    kfs = deque(maxlen=args.window)
    traj, prev = [], None
    n_tri = n_pnp = 0
    t0 = time.time()

    for k, f in enumerate(files):
        img, sc = prep(f)
        img = img.to(dev)
        with torch.no_grad():
            if prev is None:
                o = matcher({"image0": img, "image1": img})
                kp = o["keypoints0"][0].cpu().numpy()
                kfs.append({"pose": np.eye(4), "kp": kp, "pts": [None] * len(kp)})
                prev = (kp, img, sc)
                traj.append(np.eye(4))
                continue
            o = matcher({"image0": img, "image1": prev[1]})
            kp_t = o["keypoints0"][0].cpu().numpy()
            m = o["matches0"][0].cpu().numpy()
        valid = m > -1
        src, dst = np.flatnonzero(valid), m[valid]
        kf = kfs[-1]
        kp_kf = kf["kp"]

        pose = None
        obj = [kf["pts"][j] for j in dst if j < len(kf["pts"]) and kf["pts"][j] is not None]
        if len(obj) >= 12:
            idx = [i for i, j in zip(src, dst) if j < len(kf["pts"]) and kf["pts"][j] is not None]
            out = pose_from_points(K, obj, kp_t[idx])
            if out is not None:
                R, t, _ = out
                pose = np.eye(4)
                pose[:3, :3], pose[:3, 3] = R, t
                n_pnp += 1
        if pose is None:
            import cv2
            E, _ = cv2.findEssentialMat(kp_kf[dst].astype(np.float64), kp_t[src].astype(np.float64),
                                        K, method=cv2.RANSAC, threshold=1.5)
            if E is None or E.shape != (3, 3):
                traj.append(traj[-1].copy() if traj else np.eye(4))
                continue
            _, R, t, _ = cv2.recoverPose(E, kp_kf[dst].astype(np.float64),
                                         kp_t[src].astype(np.float64), K)
            step = np.eye(4)
            step[:3, :3] = R.T
            step[:3, 3] = (-R.T @ t.ravel()).ravel()
            step[:3, 3] /= max(np.linalg.norm(step[:3, 3]), 1e-9)
            step[:3, 3] *= args.kf_trans
            base = traj[-1] if traj else np.eye(4)
            pose = base @ step

        traj.append(pose.copy())
        d = np.linalg.norm(pose[:3, 3] - kf["pose"][:3, 3])
        if d > args.kf_trans:
            kp1 = kp_kf[dst][:, :] / 1.0
            kp2 = kp_t[src]
            # match coordinates were produced at 640 px width; K is written for it
            Xw, keep = triangulate_pair(K, kf["pose"], pose, kp1, kp2)
            new_pts = [None] * len(kp_t)
            for pos, match_pos in enumerate(np.flatnonzero(keep)):
                new_pts[src[match_pos]] = Xw[pos]
            n_tri += int(keep.sum())
            kfs.append({"pose": pose.copy(), "kp": kp_t, "pts": new_pts})
            prev = (kp_t, img, sc)
        if k % 300 == 0:
            print(f"  {k}/{n} kfs={len(kfs)} tri={n_tri} pnp={n_pnp} {time.time()-t0:.0f}s", flush=True)

    est = np.array([p[:3, 3] for p in traj])
    mm = min(len(est), len(gt))
    out = {"sequence": args.seq, "frames": mm, "keyframes": len(kfs),
           "triangulated": n_tri, "pnp_success": n_pnp,
           "ate_sim3_m": round(sim3_ate(est[:mm], gt[:mm]), 3),
           "runtime_s": round(time.time() - t0, 1)}
    print(out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savetxt(Path(args.out).with_suffix(".txt"), est[:mm])


if __name__ == "__main__":
    main()
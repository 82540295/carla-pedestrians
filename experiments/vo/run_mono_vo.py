"""Monocular visual odometry on KITTI, SuperPoint + SuperGlue, local map + PnP.

Purpose: give the loop-closure experiment a trajectory with real drift, instead
of injecting drift into ground-truth motion (which a referee would rightly call
an artificial problem).

Pipeline
  frame 0        : store keypoints/descriptors, pose = identity
  frame 1        : essential matrix -> R, t (unit); triangulate the matches -> map
  frame t        : SuperGlue against frame t-1; PnP against the subset of those
                   keypoints already in the 3-D map; triangulate the rest.
Scale is arbitrary (monocular), so ATE is reported after Sim(3) alignment, the
same convention the paper already uses for its own trajectories.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
SG = REPO.parent / "third_party" / "SuperGluePretrainedNetwork-master"


def build(device: str, max_kp: int = 1024):
    if str(SG) not in sys.path:
        sys.path.insert(0, str(SG))
    from models.matching import Matching
    cfg = {"superpoint": {"nms_radius": 4, "keypoint_threshold": 0.005,
                          "max_keypoints": max_kp},
           "superglue": {"weights": "outdoor", "sinkhorn_iterations": 20,
                         "match_threshold": 0.2},
           "device": device}
    return Matching(cfg).to(torch.device(device)).eval()


def prep(path: Path, long_side: int = 640):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    s = long_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(img.astype(np.float32) / 255.0)[None, None]
    return t, img.shape[1], img.shape[0]


def sim3_ate(est: np.ndarray, gt: np.ndarray) -> float:
    A = est - est.mean(0)
    B = gt - gt.mean(0)
    U, S, Vt = np.linalg.svd(A.T @ B)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, -1, -1]) @ Vt
    sc = S.sum() / (A ** 2).sum()
    err = sc * A @ R - B
    return float(np.sqrt((err ** 2).sum(1).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--frames", type=int, default=0, help="0 = all")
    ap.add_argument("--dataset", default=r"D:\bilm_tip\data\kitti_odom\dataset")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "experiments/vo/results_vo.json"))
    args = ap.parse_args()

    seq_dir = Path(args.dataset) / "sequences" / args.seq
    files = sorted((seq_dir / "image_0").glob("*.png"))
    n = args.frames or len(files)
    files = files[:n]
    gt_all = np.loadtxt(Path(args.dataset) / "poses" / f"{args.seq}.txt")
    gt = gt_all[:n].reshape(-1, 3, 4)[:, :, 3]

    matcher = build(args.device)
    dev = torch.device(args.device)
    poses = [np.eye(4)]
    prev = None
    mp_xyz, mp_desc, prev_idx = [], [], None
    t0 = time.time()
    for k, f in enumerate(files):
        img, w, h = prep(f)
        img = img.to(dev)
        with torch.no_grad():
            if prev is None:
                out = matcher({"image0": img, "image1": img})
                kp = out["keypoints0"][0].cpu().numpy()
                desc = out["descriptors0"][0].cpu().numpy().T
                prev = (kp, desc, img)
                kp_prev, desc_prev = kp, desc
                idx_prev = np.full(len(kp), -1)
                continue
            out = matcher({"image0": img, "image1": prev[2]})
            kp_t = out["keypoints0"][0].cpu().numpy()
            desc_t = out["descriptors0"][0].cpu().numpy().T
            m = out["matches0"][0].cpu().numpy()
            valid = m > -1
            src = np.flatnonzero(valid)
            dst = m[valid]
        kp_prev, desc_prev, _ = prev
        idx_prev = prev_idx if prev_idx is not None else np.full(len(kp_prev), -1)

        R, t = None, None
        in_map = idx_prev[dst] >= 0
        if in_map.sum() >= 12:
            obj = np.array([mp_xyz[i] for i in idx_prev[dst][in_map]], dtype=np.float64)
            img_pts = kp_t[src[in_map]].astype(np.float64)
            K = np.array([[500.0, 0, w / 2], [0, 500.0, h / 2], [0, 0, 1]])
            ok, rvec, tvec, inl = cv2.solvePnPRansac(
                obj, img_pts, K, None, flags=cv2.SOLVEPNP_ITERATIVE,
                reprojectionError=4.0, iterationsCount=200, confidence=0.999)
            if ok and inl is not None and len(inl) >= 10:
                R, _ = cv2.Rodrigues(rvec)
                t = tvec.ravel()
        if R is None:                      # fall back to essential matrix
            p0 = kp_prev[dst].astype(np.float64)
            p1 = kp_t[src].astype(np.float64)
            K = np.array([[500.0, 0, w / 2], [0, 500.0, h / 2], [0, 0, 1]])
            E, mask = cv2.findEssentialMat(p0, p1, K, method=cv2.RANSAC, threshold=1.0)
            if E is None or E.shape != (3, 3):
                poses.append(poses[-1].copy())
                prev = (kp_t, desc_t, img)
                prev_idx = np.full(len(kp_t), -1)
                continue
            _, R, t, mask = cv2.recoverPose(E, p0, p1, K)
            t = t.ravel()

        T = np.eye(4)
        T[:3, :3] = R.T
        T[:3, 3] = (-R.T @ t).ravel()
        poses.append(poses[-1] @ T)

        # triangulate matches whose previous keypoint is not in the map yet
        fresh = np.flatnonzero((idx_prev[dst] < 0))
        if len(mp_xyz) > 40000:          # keep the map bounded; freeze growth
            fresh = fresh[:1500]
        new_idx = np.full(len(kp_t), -1)
        for j, mi in enumerate(fresh):
            i_prev, i_cur = dst[mi], src[mi]
            P1 = poses[-2][:3]
            P2 = poses[-1][:3]
            x1 = kp_prev[i_prev].astype(np.float64)
            x2 = kp_t[i_cur].astype(np.float64)
            K = np.array([[500.0, 0, w / 2], [0, 500.0, h / 2], [0, 0, 1]])
            X = cv2.triangulatePoints(K @ P1, K @ P2, x1.reshape(2, 1), x2.reshape(2, 1))
            X = (X[:3] / X[3]).ravel()
            if not np.isfinite(X).all():
                continue
            new_idx[i_cur] = len(mp_xyz)
            mp_xyz.append(X)
            mp_desc.append(desc_t[i_cur])
        prev = (kp_t, desc_t, img)
        prev_idx = new_idx
        if k % 200 == 0:
            print(f"  {k}/{n}  map={len(mp_xyz)}  {time.time()-t0:.0f}s", flush=True)

    est = np.array([p[:3, 3] for p in poses])
    m = min(len(est), len(gt))
    ate = sim3_ate(est[:m], gt[:m])
    out = {"sequence": args.seq, "frames": m, "map_points": len(mp_xyz),
           "ate_sim3_m": round(ate, 3), "runtime_s": round(time.time() - t0, 1)}
    print(out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savetxt(Path(args.out).with_suffix(".txt"), est[:m])


if __name__ == "__main__":
    main()
"""Monocular VO on KITTI, keyframe + windowed local map. Supersedes v1.

Three fixes over run_mono_vo.py, each aimed at a specific failure seen there:
  1. keyframes only (0.5 m / 3 deg), so PnP is not run on near-duplicate frames;
  2. triangulation is gated on parallax, reprojection error and depth range,
     which is what produced 765 k conflicting points in v1;
  3. the map is a sliding window over the last W keyframes, so it cannot grow
     without bound and stale points cannot be matched against.

STATUS 2026-12-26: NOT WORKING. The map never populates (tri=0, pnp=0): every
candidate is rejected, and the trajectory is identical to the essential-matrix
fallback on every frame. v1 (run_mono_vo.py) does run end to end but drifts to
189 m on sequence 00 because its map grows to 765 k conflicting points. Neither
should be used for the ATE comparison until the index bookkeeping between a
keyframe's points and the frame being tracked is verified with a unit test.

Scale stays arbitrary (monocular); ATE is reported after Sim(3) alignment.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
SG = REPO.parent / "third_party" / "SuperGluePretrainedNetwork-master"
K = np.array([[500.0, 0, 320.0], [0, 500.0, 120.0], [0, 0, 1]])


def build(device: str, max_kp: int = 1024):
    if str(SG) not in sys.path:
        sys.path.insert(0, str(SG))
    from models.matching import Matching
    cfg = {"superpoint": {"nms_radius": 4, "keypoint_threshold": 0.005, "max_keypoints": max_kp},
           "superglue": {"weights": "outdoor", "sinkhorn_iterations": 20, "match_threshold": 0.2},
           "device": device}
    return Matching(cfg).to(torch.device(device)).eval()


def prep(path: Path, long_side: int = 640):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    s = long_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(img.astype(np.float32) / 255.0)[None, None], img.shape[1], img.shape[0]


def sim3_ate(est, gt):
    A, B = est - est.mean(0), gt - gt.mean(0)
    U, S, Vt = np.linalg.svd(A.T @ B)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, -1, -1]) @ Vt
    sc = S.sum() / max((A ** 2).sum(), 1e-9)
    return float(np.sqrt((((sc * A @ R) - B) ** 2).sum(1).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--dataset", default=r"D:\bilm_tip\data\kitti_odom\dataset")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--kf-trans", type=float, default=0.5)
    ap.add_argument("--kf-rot", type=float, default=3.0)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--step-m", type=float, default=1.0,
                    help="metric length of one essential-matrix step; the global scale is arbitrary and removed by Sim(3) at scoring time")
    ap.add_argument("--out", default=str(REPO / "experiments/vo/results_vo2.json"))
    args = ap.parse_args()

    seq_dir = Path(args.dataset) / "sequences" / args.seq / "image_0"
    files = sorted(seq_dir.glob("*.png"))
    n = args.frames or len(files)
    files = files[:n]
    gt = np.loadtxt(Path(args.dataset) / "poses" / f"{args.seq}.txt")[:n].reshape(-1, 3, 4)[:, :, 3]

    matcher = build(args.device)
    dev = torch.device(args.device)

    kfs = deque(maxlen=args.window)     # each: pose(4x4), kp, desc, pts(list of xyz or None)
    pose = np.eye(4)
    traj = []
    prev = None                          # (kp, desc, img) of previous frame
    prev_kf_pts = None
    t0 = time.time()
    n_tri = n_pnp = 0

    for k, f in enumerate(files):
        img, w, h = prep(f)
        img = img.to(dev)
        with torch.no_grad():
            if prev is None:
                o = matcher({"image0": img, "image1": img})
                kp = o["keypoints0"][0].cpu().numpy()
                desc = o["descriptors0"][0].cpu().numpy().T
                kfs.append({"pose": np.eye(4), "kp": kp, "desc": desc,
                            "pts": [None] * len(kp)})
                prev = (kp, desc, img)
                traj.append(np.eye(4))
                continue
            o = matcher({"image0": img, "image1": prev[2]})
            kp_t = o["keypoints0"][0].cpu().numpy()
            desc_t = o["descriptors0"][0].cpu().numpy().T
            m = o["matches0"][0].cpu().numpy()
        valid = m > -1
        src, dst = np.flatnonzero(valid), m[valid]

        # ---- pose against the last keyframe's 3-D points
        last = kfs[-1]
        kp_prev, _, _ = prev
        obj, img_pts = [], []
        for i, j in zip(src, dst):
            p3 = last["pts"][j] if j < len(last["pts"]) else None
            if p3 is not None:
                obj.append(p3)
                img_pts.append(kp_t[i])
        R_t = t_t = None
        if len(obj) >= 12:
            obj = np.asarray(obj, np.float64)
            ok, rvec, tvec, inl = cv2.solvePnPRansac(
                obj, np.asarray(img_pts, np.float64), K, None,
                flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError=4.0,
                iterationsCount=200, confidence=0.999)
            if ok and inl is not None and len(inl) >= 10:
                R_t, _ = cv2.Rodrigues(rvec)
                t_t = tvec.ravel()
                n_pnp += 1
        if R_t is None:
            E, _ = cv2.findEssentialMat(kp_prev[dst].astype(np.float64),
                                        kp_t[src].astype(np.float64), K,
                                        method=cv2.RANSAC, threshold=1.0)
            if E is not None and E.shape == (3, 3):
                _, R_t, t_t, _ = cv2.recoverPose(E, kp_prev[dst].astype(np.float64),
                                                 kp_t[src].astype(np.float64), K)
                t_t = t_t.ravel()
                t_t = t_t / max(np.linalg.norm(t_t), 1e-9) * args.step_m
            else:
                traj.append(pose.copy())
                prev = (kp_t, desc_t, img)
                continue

        T = np.eye(4)
        T[:3, :3] = R_t.T
        T[:3, 3] = (-R_t.T @ np.asarray(t_t).ravel()).ravel()
        pose = pose @ T
        traj.append(pose.copy())

        # ---- keyframe?
        d = np.linalg.norm(pose[:3, 3] - kfs[-1]["pose"][:3, 3])
        cosang = (np.trace(pose[:3, :3].T @ kfs[-1]["pose"][:3, :3]) - 1.0) / 2.0
        ang = math.degrees(math.acos(min(1.0, max(-1.0, cosang))))
        if d > args.kf_trans or ang > args.kf_rot:
            new_pts = [None] * len(kp_t)
            idx_prev = {int(j): last["pts"][j] for j in dst}
            for i, j in zip(src, dst):
                if idx_prev.get(int(j)) is not None:
                    continue
                P1, P2 = last["pose"][:3], pose[:3]
                X = cv2.triangulatePoints(K @ P1, K @ P2,
                                          kp_prev[j].astype(np.float64).reshape(2, 1),
                                          kp_t[i].astype(np.float64).reshape(2, 1))
                if abs(X[3, 0]) < 1e-9:
                    continue
                X = (X[:3] / X[3]).ravel()
                if not np.isfinite(X).all() or not (0.2 < X[2] < 200.0):
                    continue
                rp = K @ (R_t.T @ (X - pose[:3, 3]))
                if rp[2] <= 0 or np.linalg.norm(rp[:2] / rp[2] - kp_t[i]) > 4.0:
                    continue
                v1 = X - last["pose"][:3, 3]
                v2 = X - pose[:3, 3]
                cosang = v1 @ v2 / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-9)
                if math.degrees(math.acos(min(1.0, max(-1.0, cosang)))) < 0.3:
                    continue
                new_pts[i] = X
                n_tri += 1
            kfs.append({"pose": pose.copy(), "kp": kp_t, "desc": desc_t, "pts": new_pts})
            prev = (kp_t, desc_t, img)   # track against the NEW keyframe, not the last frame
        if k % 300 == 0:
            print(f"  {k}/{n} kfs={len(kfs)} tri={n_tri} pnp={n_pnp} "
                  f"{time.time()-t0:.0f}s", flush=True)

    est = np.array([p[:3, 3] for p in traj])
    mm = min(len(est), len(gt))
    ate = sim3_ate(est[:mm], gt[:mm])
    out = {"sequence": args.seq, "frames": mm, "keyframes": len(kfs),
           "triangulated": n_tri, "pnp_success": n_pnp,
           "ate_sim3_m": round(ate, 3), "runtime_s": round(time.time() - t0, 1)}
    print(out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savetxt(Path(args.out).with_suffix(".txt"), est[:mm])


if __name__ == "__main__":
    main()
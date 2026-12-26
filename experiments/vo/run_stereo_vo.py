"""Stereo-depth VO on KITTI: a coherent drifting trajectory for the loop experiment.

Mono VO kept failing on scale. Essential-matrix translation has two signs and no
metric length, so the trajectory bent and its heading error had a median of 52
degrees against ground truth. KITTI odometry ships rectified stereo, so every
SuperPoint keypoint gets a metric depth from SGBM disparity and PnP then returns a
metric pose: no triangulation, no sign ambiguity. Drift still accumulates because
nothing closes a loop -- which is the point, since the verified loops are what we
want to measure on top of it.

Frame i is matched against the newest keyframe, PnP'd against that keyframe's
world points, and promoted to a keyframe itself once it has moved kf-trans
metres. When PnP fails the previous pose is carried forward, so the trajectory
degrades smoothly instead of jumping.

Usage:
  python experiments/vo/run_stereo_vo.py --seq 00 --frames 400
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from geometry import pose_from_points, sim3_ate  # noqa: E402

REPO = HERE.parents[1]
SG = REPO.parent / "third_party" / "SuperGluePretrainedNetwork-master"
W, H = 640, 194
S = W / 1241.0
FX, FY, CX, CY = 718.856 * S, 718.856 * S, 607.193 * S, 185.216 * S
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]])
BASELINE = 0.54


def build(device, max_kp=1024):
    if str(SG) not in sys.path:
        sys.path.insert(0, str(SG))
    from models.matching import Matching
    cfg = {"superpoint": {"nms_radius": 4, "keypoint_threshold": 0.005, "max_keypoints": max_kp},
           "superglue": {"weights": "outdoor", "sinkhorn_iterations": 20, "match_threshold": 0.2},
           "device": device}
    return Matching(cfg).to(torch.device(device)).eval()


def read_pair(root, seq, i):
    a = cv2.imread(str(root / "sequences" / seq / "image_0" / f"{i:06d}.png"), 0)
    b = cv2.imread(str(root / "sequences" / seq / "image_1" / f"{i:06d}.png"), 0)
    a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
    b = cv2.resize(b, (W, H), interpolation=cv2.INTER_AREA)
    return a, b


def stereo_depth(a, b):
    sg = cv2.StereoSGBM_create(minDisparity=0, numDisparities=64, blockSize=5,
                               P1=8 * 5 * 5, P2=32 * 5 * 5, uniquenessRatio=10,
                               speckleWindowSize=50, speckleRange=2,
                               disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disp = sg.compute(a, b).astype(np.float32) / 16.0
    depth = np.full(disp.shape, np.nan, dtype=np.float32)
    ok = disp > 0.5
    depth[ok] = FX * BASELINE / disp[ok]
    return depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--dataset", default=r"D:\bilm_tip\data\kitti_odom\dataset")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--kf-trans", type=float, default=1.0)
    ap.add_argument("--out", default=r"D:\bilm_tip\logs\vo_stereo_00.json")
    args = ap.parse_args()

    root = Path(args.dataset)
    gt = np.loadtxt(root / "poses" / f"{args.seq}.txt")[:, [3, 7, 11]]
    n = len(gt) if not args.frames else min(args.frames, len(gt))
    m = build(args.device)

    pose = np.eye(4)
    traj = []
    kf = None
    n_pnp = n_fail = 0
    t0 = time.time()

    with torch.no_grad():
        for i in range(n):
            a, b = read_pair(root, args.seq, i)
            inp = torch.from_numpy(a.astype(np.float32) / 255.0)[None, None].to(args.device)
            f = m.superpoint({"image": inp})
            kp = f["keypoints"][0][:, :2].cpu().numpy()
            desc, score = f["descriptors"][0], f["scores"][0]

            depth = stereo_depth(a, b)
            h, w = depth.shape
            xs = np.clip(np.round(kp[:, 0]).astype(int), 0, w - 1)
            ys = np.clip(np.round(kp[:, 1]).astype(int), 0, h - 1)
            d = depth[ys, xs]
            good = np.isfinite(d) & (d > 0.5) & (d < 80.0)

            if i == 0:
                tri = np.stack([(kp[:, 0] - CX) / FX, (kp[:, 1] - CY) / FY, np.ones(len(kp))], 1) * d[:, None]
                kf = {"pose": pose.copy(), "kp": kp[good], "desc": desc[:, good],
                      "score": score[good], "xyz": tri[good]}
                traj.append(pose.copy())
                continue

            data = {"keypoints0": torch.from_numpy(kf["kp"][None].astype(np.float32)).to(args.device),
                    "keypoints1": torch.from_numpy(kp[None].astype(np.float32)).to(args.device),
                    "descriptors0": kf["desc"][None], "descriptors1": desc[None],
                    "scores0": kf["score"][None], "scores1": score[None],
                    "image0": inp, "image1": inp}
            sg = m.superglue(data)
            idx = sg["matches0"][0].cpu().numpy()
            sel = idx > -1
            new_pose = None
            if sel.sum() >= 12:
                R, t = kf["pose"][:3, :3], kf["pose"][:3, 3]
                world = (R @ kf["xyz"].T).T + t
                pts2 = kp[idx[sel]]
                cand = pose_from_points(K, world[sel], pts2)
                if cand is not None:
                    Rp, tp, nin = cand
                    new_pose = np.eye(4)
                    new_pose[:3, :3], new_pose[:3, 3] = Rp, tp
                    n_pnp += 1
            if new_pose is None:
                n_fail += 1
                new_pose = pose.copy()
                new_pose[:3, 3] += pose[:3, :3] @ np.array([0.0, 0.0, 0.6])
            pose = new_pose
            traj.append(pose.copy())

            if np.linalg.norm(pose[:3, 3] - kf["pose"][:3, 3]) > args.kf_trans and good.sum() > 40:
                tri = np.stack([(kp[:, 0] - CX) / FX, (kp[:, 1] - CY) / FY, np.ones(len(kp))], 1) * d[:, None]
                kf = {"pose": pose.copy(), "kp": kp[good], "desc": desc[:, good],
                      "score": score[good], "xyz": tri[good]}

            if i % 300 == 0:
                print(f"  {i}/{n} pnp={n_pnp} fail={n_fail} {time.time()-t0:.0f}s", flush=True)

    est = np.array([p[:3, 3] for p in traj])
    mm = min(len(est), n)
    out = {"sequence": args.seq, "frames": mm, "pnp_success": n_pnp, "pnp_fail": n_fail,
           "ate_sim3_m": round(sim3_ate(est[:mm], gt[:mm]), 3),
           "runtime_s": round(time.time() - t0, 1)}
    print(out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savetxt(Path(args.out).with_suffix(".txt"),
               np.array([p[:3].ravel() for p in traj[:mm]]))


if __name__ == "__main__":
    main()
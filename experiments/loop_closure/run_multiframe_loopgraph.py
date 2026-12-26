"""Loop edges from a small triangulated map instead of one frame's depth.

Both single-pair estimators topped out at a direction correlation of 0.49 and
0.55: a point's depth measured once, at 640 or at native resolution, is not
accurate enough to say where a loop partner sits metres away. Here the map around
qi is triangulated from qi against two later frames using the metric VO poses, so
every map point is constrained by more than one view, and cj is then PnP'd against
that map through the qi keypoints it shares.

Judgement is built in: on a subset it reports the median direction correlation and
the ATE improvement; it does not dress up a weak measurement as a result.

Usage:
  python experiments/loop_closure/run_multiframe_loopgraph.py --limit 30
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "vo"))
from geometry import sim3_ate, triangulate_pair  # noqa: E402
from run_measured_posegraph import load_poses, pick_pairs, solve  # noqa: E402
from run_stereo_vo import K, build, read_pair  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--poses", default=r"D:\bilm_tip\logs\vo_stereo_00.txt")
    ap.add_argument("--pairs", default=r"experiments/vpr_external/pairs_kitti/00.csv")
    ap.add_argument("--dataset", default=r"D:\bilm_tip\data\kitti_odom\dataset")
    ap.add_argument("--gt", default=r"D:\bilm_tip\data\kitti_odom\dataset\poses\00.txt")
    ap.add_argument("--mode", default="ours")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--w-loop", type=float, default=3.0)
    ap.add_argument("--bases", default="2,4")
    ap.add_argument("--out", default=r"experiments/loop_closure/results_multiframe_loopgraph.json")
    args = ap.parse_args()

    poses = load_poses(args.poses)
    est = np.array([p[:3, 3] for p in poses])
    gt = np.loadtxt(args.gt)[:, [3, 7, 11]][: len(est)]
    root = Path(args.dataset)
    m = build("cuda")
    cache = {}

    def feats(i):
        if i not in cache:
            a, _ = read_pair(root, args.seq, i)
            with torch.no_grad():
                inp = torch.from_numpy(a.astype(np.float32) / 255.0)[None, None].cuda()
                f = m.superpoint({"image": inp})
            cache[i] = (f["keypoints"][0][:, :2].cpu().numpy(),
                        f["descriptors"][0].cpu(), f["scores"][0].cpu())
        return cache[i]

    def match(i, j):
        k0, d0, s0 = feats(i)
        k1, d1, s1 = feats(j)
        img0 = torch.from_numpy(read_pair(root, args.seq, i)[0].astype(np.float32) / 255.0)[None, None].cuda()
        data = {"keypoints0": torch.from_numpy(k0[None].astype(np.float32)).cuda(),
                "keypoints1": torch.from_numpy(k1[None].astype(np.float32)).cuda(),
                "descriptors0": d0[None].cuda(), "descriptors1": d1[None].cuda(),
                "scores0": s0[None].cuda(), "scores1": s1[None].cuda(),
                "image0": img0, "image1": img0}
        sg = m.superglue(data)
        idx = sg["matches0"][0].cpu().numpy()
        sel = idx > -1
        return np.flatnonzero(sel), idx[sel]

    bases = [int(b) for b in args.bases.split(",")]
    edges = pick_pairs(args.pairs, args.mode)
    if args.limit:
        edges = edges[: args.limit]

    meas = []
    reasons = {}
    for qi, cj in edges:
        kq = feats(qi)[0]
        # build a map anchored at qi from two later baselines
        pts, qidx = [], []
        for b in bases:
            j = qi + b
            if j >= len(poses):
                continue
            s0, s1 = match(qi, j)
            if len(s0) < 25:
                reasons['matches'] = reasons.get('matches', 0) + 1
                continue
            Xw, keep = triangulate_pair(K, poses[qi], poses[j], kq[s0], feats(j)[0][s1])
            pts.append(Xw)
            qidx.append(s0[keep])
        if not pts:
            reasons['no_base'] = reasons.get('no_base', 0) + 1
            continue
        Xw = np.concatenate(pts)
        qidx = np.concatenate(qidx)
        if len(Xw) < 25:
            reasons['tris'] = reasons.get('tris', 0) + 1
            continue

        s0, s1 = match(qi, cj)
        lut = {int(a): int(b) for a, b in zip(s0, s1)}
        sel = np.array([q for q in qidx if int(q) in lut], dtype=int)
        if len(sel) < 12:
            reasons['overlap'] = reasons.get('overlap', 0) + 1
            continue
        mask = np.isin(qidx, sel)
        obj = Xw[mask]
        img = feats(cj)[0][[lut[int(q)] for q in qidx[mask]]].astype(np.float64)
        okp, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, K, None, flags=cv2.SOLVEPNP_ITERATIVE,
                                                  reprojectionError=4.0, iterationsCount=500,
                                                  confidence=0.999)
        if not okp or inl is None or len(inl) < 8:
            reasons['pnp'] = reasons.get('pnp', 0) + 1
            continue
        R, _ = cv2.Rodrigues(rvec)
        # solvePnP gives world-to-camera, so the camera centre is -R^T t and the
        # displacement is that centre minus qi's. Using tvec itself was the reason
        # every measured edge came out at a third of its true length.
        C = -R.T @ tvec.ravel()
        disp = C - poses[qi][:3, 3]
        truth = est[cj] - est[qi]
        if np.linalg.norm(truth) < 1e-6:
            continue
        meas.append((qi, cj, R, disp, poses[qi][:3, :3], truth, len(inl), len(obj)))

    print("failure reasons:", reasons)
    out = {"tried": len(edges), "measured": len(meas), "ate_none_m": round(sim3_ate(est, gt), 3)}
    out["edges"] = [
        {"qi": int(q), "cj": int(c), "d": [float(v) for v in disp], "t": [float(v) for v in truth]}
        for (q, c, _R, disp, _Rq, truth, _ni, _np) in meas
    ]
    if meas:
        out["inliers_median"] = int(np.median([x[6] for x in meas]))
        out["points_median"] = int(np.median([x[7] for x in meas]))
        ratios = [float(np.linalg.norm(x[3])) / float(np.linalg.norm(x[5])) for x in meas]
        out["ratio_median"] = round(float(np.median(ratios)), 3)
        out["ratio_p10"] = round(float(np.percentile(ratios, 10)), 3)
        out["ratio_p90"] = round(float(np.percentile(ratios, 90)), 3)
        for sg in (1, -1):
            cs = []
            for qi, cj, R, tt, Rw, truth, _, _ in meas:
                v = sg * tt
                cs.append(float(v @ truth / max(np.linalg.norm(v) * np.linalg.norm(truth), 1e-9)))
            out[f"cos_median_sign{sg}"] = round(float(np.median(cs)), 3)
        best = max((1, -1), key=lambda s: out[f"cos_median_sign{s}"])
        targets = [best * tt for _, _, _, tt, Rw, _, _, _ in meas]
        opt = solve(est, [(q, c) for q, c, *_ in meas], targets, args.w_loop)
        out["sign"] = best
        out["ate_loop_m"] = round(sim3_ate(opt, gt), 3)
        out["drop_pct"] = round(100 * (1 - out["ate_loop_m"] / out["ate_none_m"]), 2)
    print(json.dumps(out, indent=2))
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
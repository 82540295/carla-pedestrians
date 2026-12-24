"""SuperPoint + SuperGlue on the same candidate pairs as the patch verifier.

The patch-agreement gate in the paper is a *verification* rule: given a pair of
frames that a retrieval front end already proposed, decide whether they show the
same place.  Reviewers will ask how it compares against a learned local-feature
matcher on exactly that task, so this script runs SuperGlue over the candidate
population written by ``experiments/patch_verify/run_patch_verify.py`` and
reports the same statistics (AP, PR curve, operating points, latency).

Nothing here re-mines candidates: the CSVs are the ground truth of "what the
front end proposed", which keeps the comparison honest.

Usage
-----
    python experiments/patch_verify/baselines/run_superglue_baseline.py \
        --frames-root D:\\bilm_tip\\data\\frames\\NLM_Repro_Assets_20261128\\datasets \
        --limit 50          # smoke test first

Weights come from the upstream SuperGluePretrainedNetwork release; point
``--superglue-root`` at a checkout that contains ``models/``.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np  # noqa: E402

from bilm import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SEQ_ORDER = [
    "Town05Data_IMU_Fusion",
    "Town03Data_IMU_Fusion",
    "Town07Data_IMU_Fusion",
    "KITTI07Data_IMU_Fusion",
    "00",
    "05",
    "06",
]
SHORT = {
    "Town05Data_IMU_Fusion": "Town05",
    "Town03Data_IMU_Fusion": "Town03",
    "Town07Data_IMU_Fusion": "Town07",
    "KITTI07Data_IMU_Fusion": "KITTI07",
    "00": "00",
    "05": "05",
    "06": "06",
}
# SuperGlue was trained on street scenes for the outdoor weights; every sequence
# here is a street scene, so one set of weights is used throughout and the
# indoor weights are only touched by --weights indoor as a sensitivity check.
WEIGHT_FILES = {"outdoor": "superglue_outdoor.pth", "indoor": "superglue_indoor.pth"}


def list_frames(seq_dir: str) -> list:
    names = [f for f in os.listdir(seq_dir) if f.endswith(".png") and f[:-4].isdigit()]
    names.sort(key=lambda f: int(f[:-4]))
    return [os.path.join(seq_dir, f) for f in names]


def read_pairs(path: str):
    qi, cj, dist, cos, lab = [], [], [], [], []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            qi.append(int(float(row["qi"])))
            cj.append(int(float(row["cj"])))
            dist.append(float(row["dist_m"]))
            cos.append(float(row["cos"]))
            lab.append(int(float(row["label"])))
    return (
        np.asarray(qi, dtype=np.int64),
        np.asarray(cj, dtype=np.int64),
        np.asarray(dist, dtype=np.float64),
        np.asarray(cos, dtype=np.float64),
        np.asarray(lab, dtype=np.int8),
    )


def load_gray(path: str, max_side: int):
    import cv2

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    h, w = img.shape[:2]
    scale = max_side / float(max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                         interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def build_matcher(superglue_root: str, weights: str, device: str, max_keypoints: int,
                  match_threshold: float, backend: str = "superglue"):
    if backend == "lightglue":
        import sys as _sys
        import torch
        from pathlib import Path
        _sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "matcher_swap"))
        from lightglue_matcher import LightGlueMatching
        return LightGlueMatching(max_keypoints=max_keypoints).to(torch.device(device)).eval()

    if superglue_root not in sys.path:
        sys.path.insert(0, superglue_root)
    import torch  # noqa: E402
    from models.matching import Matching  # noqa: E402  (upstream code)

    # upstream resolves "indoor"/"outdoor" to models/weights/superglue_<x>.pth
    config = {
        "superpoint": {
            "nms_radius": 4,
            "keypoint_threshold": 0.005,
            "max_keypoints": max_keypoints,
        },
        "superglue": {
            "weights": weights,
            "sinkhorn_iterations": 20,
            "match_threshold": match_threshold,
        },
        "device": device,
    }
    matcher = Matching(config)  # upstream ignores the device field, so move it here
    return matcher.to(torch.device(device)).eval()


def geometric_inliers(kp0, kp1, matches, ransac_px: float):
    """Fundamental-matrix inliers among the SuperGlue matches."""
    import cv2

    if matches.shape[0] < 8:
        return 0, 0.0
    p0 = kp0[matches[:, 0]].astype(np.float64)
    p1 = kp1[matches[:, 1]].astype(np.float64)
    try:
        model, mask = cv2.findFundamentalMat(
            p0, p1, cv2.USAC_MAGSAC, ransac_px, 0.999, 1000
        )
    except (AttributeError, cv2.error):  # older OpenCV, or a degenerate sample
        try:
            model, mask = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, ransac_px, 0.999, 1000)
        except cv2.error:
            return 0, 0.0
    if model is None or mask is None:
        return 0, 0.0
    mask = mask.ravel().astype(bool)
    n_in = int(mask.sum())
    return n_in, n_in / float(max(matches.shape[0], 1))


def score_block(scores, labels, n_points=200):
    ap = stats.average_precision(scores, labels)
    curve = stats.pr_curve(scores, labels)
    rec, prec = curve["recall"], curve["precision"]
    if len(rec) > n_points:
        idx = np.unique(np.linspace(0, len(rec) - 1, n_points).astype(int))
        rec, prec = rec[idx], prec[idx]
    return {
        "ap": None if not np.isfinite(ap) else round(float(ap), 4),
        "n_pos": int(np.sum(labels)),
        "n_total": int(len(labels)),
        "curve": {
            "recall": [round(float(x), 4) for x in rec],
            "precision": [round(float(x), 4) for x in prec],
        },
    }


def operating_point(scores, labels, thr):
    acc = np.asarray(scores) >= thr
    tp = int(np.sum(acc & labels))
    n_pos = int(np.sum(labels))
    n_acc = int(np.sum(acc))
    return {
        "threshold": round(float(thr), 4),
        "n_accepted": n_acc,
        "tp": tp,
        "precision": round(tp / n_acc, 4) if n_acc else None,
        "recall": round(tp / n_pos, 4) if n_pos else None,
    }


def best_f1_threshold(scores, labels):
    """Threshold that maximises F1 on the given population."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    if labels.sum() == 0 or labels.all():
        return float(np.median(scores)) if len(scores) else 0.0
    order = np.argsort(-scores)
    s, y = scores[order], labels[order]
    tp = np.cumsum(y)
    fp = np.cumsum(~y)
    f1 = 2 * tp / np.maximum(2 * tp + fp + (labels.sum() - tp), 1)
    k = int(np.argmax(f1))
    return float(s[k])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames-root",
                    default=r"D:\bilm_tip\data\frames\NLM_Repro_Assets_20261128\datasets")
    ap.add_argument("--matcher", choices=["superglue", "lightglue"], default="superglue")
    ap.add_argument("--pairs-dir", default=os.path.join(os.path.dirname(HERE), "pairs"))
    ap.add_argument("--superglue-root", default=r"D:\bilm_tip\third_party\SuperGluePretrainedNetwork-master")
    ap.add_argument("--weights", default="outdoor", choices=sorted(WEIGHT_FILES))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--max-keypoints", type=int, default=1024)
    ap.add_argument("--match-threshold", type=float, default=0.2)
    ap.add_argument("--ransac-px", type=float, default=1.5)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--seqs", default=",".join(SEQ_ORDER))
    ap.add_argument("--limit", type=int, default=0, help="per-sequence cap, for smoke tests")
    ap.add_argument("--frames-subdir", default="",
                    help="appended to <frames-root>/<seq>/, e.g. image_0")
    ap.add_argument("--json", default=os.path.join(HERE, "results_superglue.json"))
    ap.add_argument("--md", default=os.path.join(HERE, "SUPERGLUE.md"))
    args = ap.parse_args(argv)

    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("cuda requested but torch.cuda.is_available() is False")

    weights = args.weights
    matcher = build_matcher(args.superglue_root, weights, args.device,
                            args.max_keypoints, args.match_threshold, args.matcher)

    out = {
        "protocol": {
            "matcher": "SuperPoint(max_keypoints=%d) + SuperGlue(%s), match_threshold=%.2f"
                       % (args.max_keypoints, args.weights, args.match_threshold),
            "input": "grayscale, long side %d px" % args.max_side,
            "geometric_check": "fundamental matrix, USAC_MAGSAC, %.1f px, 1000 iters" % args.ransac_px,
            "candidates": "the patch-verifier pair CSVs, unchanged",
            "device": args.device,
            "torch": torch.__version__,
        },
        "sequences": {},
    }
    seqs = [s for s in args.seqs.split(",") if s]
    latencies = []
    raw = {}

    for seq in seqs:
        tag = SHORT.get(seq, seq)
        pairs_csv = os.path.join(args.pairs_dir, f"{tag}.csv")
        seq_dir = os.path.join(args.frames_root, seq, args.frames_subdir)
        if not (os.path.exists(pairs_csv) and os.path.isdir(seq_dir)):
            print(f"  skip {seq}: missing pairs or frames", flush=True)
            continue
        qi, cj, dist, cos, lab = read_pairs(pairs_csv)
        frames = list_frames(seq_dir)[:: args.stride]
        n = len(frames)
        if max(qi.max(), cj.max()) >= n:
            raise SystemExit(f"{seq}: pair index exceeds {n} strided frames")
        if args.limit:
            qi, cj, dist, cos, lab = qi[: args.limit], cj[: args.limit], \
                dist[: args.limit], cos[: args.limit], lab[: args.limit]

        print(f"  {seq}: {len(qi)} pairs, {int(lab.sum())} positives", flush=True)
        m = len(qi)
        n_match = np.zeros(m, dtype=np.float32)
        n_in = np.zeros(m, dtype=np.float32)
        ratio = np.zeros(m, dtype=np.float32)
        t0 = time.time()

        # Every strided frame is decoded once and kept as a tensor: the pair
        # order jumps around, so an LRU cache would thrash and re-decode PNGs.
        used = np.unique(np.concatenate([qi, cj]))
        print(f"    decoding {len(used)} distinct frames", flush=True)
        imgs = {int(i): torch.from_numpy(load_gray(frames[int(i)], args.max_side))[None, None]
                for i in used}

        def img(i):
            return imgs[int(i)]

        dev = torch.device(args.device)

        # A sequence takes tens of minutes on a laptop GPU, so the per-pair
        # scores go to disk every few hundred pairs: an interrupted run picks up
        # where it stopped instead of restarting the sequence.
        parts_dir = os.path.join(os.path.dirname(args.json), "parts")
        os.makedirs(parts_dir, exist_ok=True)
        part_p = os.path.join(parts_dir, f"{tag}.npz")
        start_k = 0
        if os.path.exists(part_p):
            try:
                sav = np.load(part_p)
                if (int(sav["done"]) <= m and sav["n_match"].shape[0] == m):
                    n_match[: int(sav["done"])] = sav["n_match"][: int(sav["done"])]
                    n_in[: int(sav["done"])] = sav["n_in"][: int(sav["done"])]
                    ratio[: int(sav["done"])] = sav["ratio"][: int(sav["done"])]
                    start_k = int(sav["done"])
                    print(f"    resuming at {start_k}/{m}", flush=True)
            except Exception:  # a truncated checkpoint is simply ignored
                start_k = 0

        for k in range(start_k, m):
            a, b = img(int(qi[k])).to(dev), img(int(cj[k])).to(dev)
            t = time.time()
            with torch.no_grad():
                pred = matcher({"image0": a, "image1": b})
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            if k >= 5:
                latencies.append((time.time() - t) * 1000.0)
            kp0 = pred["keypoints0"][0].cpu().numpy()
            kp1 = pred["keypoints1"][0].cpu().numpy()
            m0 = pred["matches0"][0].cpu().numpy()
            valid = m0 > -1
            matches = np.stack([np.flatnonzero(valid), m0[valid]], axis=1) if valid.any() \
                else np.zeros((0, 2), dtype=np.int64)
            n_match[k] = matches.shape[0]
            ni, r = geometric_inliers(kp0, kp1, matches, args.ransac_px)
            n_in[k] = ni
            ratio[k] = r
            if (k + 1) % 200 == 0:
                el = time.time() - t0
                np.savez(part_p, done=np.int64(k + 1), n_match=n_match, n_in=n_in,
                         ratio=ratio)
                print(f"    {k + 1}/{m}  {el:.0f}s  eta {el / (k + 1) * (m - k - 1):.0f}s",
                      flush=True)
        np.savez(part_p, done=np.int64(m), n_match=n_match, n_in=n_in, ratio=ratio)

        blk = {
            "n_candidates": int(m),
            "n_pos": int(lab.sum()),
            "n_queries": int(len(np.unique(qi))),
            "scores": {
                "inliers": score_block(n_in, lab),
                "inlier_ratio": score_block(ratio, lab),
                "matches": score_block(n_match, lab),
            },
            "means": {
                "matches": round(float(n_match.mean()), 2),
                "inliers": round(float(n_in.mean()), 2),
                "inlier_ratio": round(float(ratio.mean()), 4),
            },
            "operating_points": {
                "inliers>=15": operating_point(n_in, lab, 15),
                "inliers>=30": operating_point(n_in, lab, 30),
                "inlier_ratio>=0.3": operating_point(ratio, lab, 0.3),
            },
            "f1_threshold_inliers": round(best_f1_threshold(n_in, lab), 3),
            "f1_threshold_ratio": round(best_f1_threshold(ratio, lab), 4),
        }
        out["sequences"][seq] = blk
        raw[seq] = {"inliers": n_in, "inlier_ratio": ratio, "matches": n_match,
                    "labels": lab}
        # dump after every sequence so a long run leaves usable partial results
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"    AP inliers={blk['scores']['inliers']['ap']} "
              f"ratio={blk['scores']['inlier_ratio']['ap']} "
              f"matches={blk['scores']['matches']['ap']}", flush=True)

    # macro AP over sequences that actually contain a true revisit, mirroring
    # experiments/patch_verify/run_patch_verify.py
    for key in ("inliers", "inlier_ratio", "matches"):
        vals = [b["scores"][key]["ap"] for b in out["sequences"].values()
                if b["scores"][key]["ap"] is not None]
        out[f"ap_macro_{key}"] = round(float(np.mean(vals)), 4) if vals else None

    # threshold transfer: calibrate on one sequence, deploy on the others.  This
    # mirrors the claim the paper makes about cosine thresholds, so the numbers
    # are computed for the matcher too.
    transfer = []
    for src, blk in out["sequences"].items():
        if blk["n_pos"] == 0:
            continue
        for key, field in (("inliers", "f1_threshold_inliers"),
                           ("inlier_ratio", "f1_threshold_ratio")):
            thr = blk[field]
            row = {"calibrated_on": SHORT.get(src, src), "score": key, "threshold": thr,
                   "applied": {}}
            for dst, d in raw.items():
                row["applied"][SHORT.get(dst, dst)] = operating_point(d[key], d["labels"], thr)
            transfer.append(row)
    out["threshold_transfer"] = transfer
    if latencies:
        lat = np.asarray(latencies)
        out["latency_ms"] = {
            "median": round(float(np.median(lat)), 2),
            "p90": round(float(np.percentile(lat, 90)), 2),
            "n": int(lat.size),
        }

    with open(args.json, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {args.json}")
    return out


if __name__ == "__main__":
    main()
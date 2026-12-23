#!/usr/bin/env python3
"""Patch-agreement verifier: precision--recall curves on re-encoded frames.

The manuscript's Fig.~\ref{fig:patch} reports the per-patch agreement statistic
on five hand-picked loop edges.  This script replaces that anecdote with a
population: every loop candidate the frozen DINOv2-S descriptor proposes for a
query frame is scored twice, once by the pooled cosine the deployed gate
thresholds and once by the patch-agreement statistic of Eq.~\ref{eq:patch-agree},
and both scores are swept into precision--recall curves.

Protocol
--------
* Frames are the released PNGs of each sequence, sampled every ``--stride``
  frames.  Each frame is resized to 518 x 392 (the geometry used to produce the
  shipped ``pr_dinov2s.npy``), ImageNet-normalised and encoded by DINOv2-S
  ViT-S/14; the 1036 patch tokens are reshaped to a 28 x 37 grid, the CLS token
  dropped.
* Candidates: for every query ``t`` the ``--topk`` highest-cosine earlier
  frames ``j`` with ground-truth arc separation ``>= --arc-min`` (50 m, the
  deployed arc gate and the audit protocol of Table III).
* A candidate is a *positive* (true loop edge) iff the ground-truth positions
  of ``t`` and ``j`` are within ``--radius`` (10 m) --- the same ball the VPR
  audit uses.
* Scores: ``pooled`` = cosine of the mean-pooled unit descriptors (this is
  what the gate thresholds at 0.94); ``patch`` = share of the 1036 patch pairs
  with cosine above 0.9 (Eq. 1); ``patch_p90`` = 90th percentile of the same
  patch cosines.

The re-extraction is validated against the shipped embeddings: the pooled
cosine of a sampled frame against its ``pr_dinov2s.npy`` row is reported as
``cross_check`` (should be ~1.0 up to float16 storage).

Outputs (next to this script unless overridden):
  results_patch_verify.json   numeric results, curve points, config
  PR_PATCH.md                 markdown tables
  fig_pr_patch.pdf            two-panel figure (PR curves + score separation)
  pairs/<seq>.csv             every scored candidate pair

Exit code 0 on success.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np  # noqa: E402

from bilm import seqio, stats, vpr  # noqa: E402

SEQ_ORDER = [
    "Town05Data_IMU_Fusion",
    "Town03Data_IMU_Fusion",
    "Town07Data_IMU_Fusion",
    "KITTI07Data_IMU_Fusion",
]
SHORT = {
    "Town05Data_IMU_Fusion": "Town05",
    "Town03Data_IMU_Fusion": "Town03",
    "Town07Data_IMU_Fusion": "Town07",
    "KITTI07Data_IMU_Fusion": "KITTI07",
}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
GRID = (28, 37)          # rows, cols of the 392 x 518 DINOv2-S patch grid
IMG = (518, 392)         # cv2 (width, height)


# --------------------------------------------------------------------------- io
def list_frames(seq_dir: str) -> list:
    names = [f for f in os.listdir(seq_dir) if f.endswith(".png") and f[:-4].isdigit()]
    names.sort(key=lambda f: int(f[:-4]))
    return [os.path.join(seq_dir, f) for f in names]


def _load_one(path: str) -> np.ndarray:
    import cv2

    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    img = cv2.resize(img, IMG, interpolation=cv2.INTER_AREA)
    rgb = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return (rgb - MEAN[:, None, None]) / STD[:, None, None]


def encode(paths: list, model_dir: str, batch: int = 8, log_every: int = 200):
    """Return (pooled[N,384] unit float32, patches[N,1036,384] float16)."""
    import torch
    from transformers import AutoModel

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model = AutoModel.from_pretrained(model_dir).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n = len(paths)
    pooled = np.empty((n, 384), dtype=np.float32)
    patches = np.empty((n, GRID[0] * GRID[1], 384), dtype=np.float16)
    t0 = time.time()
    for s in range(0, n, batch):
        chunk = paths[s : s + batch]
        x = torch.from_numpy(np.stack([_load_one(p) for p in chunk]))
        with torch.no_grad():
            h = model(x).last_hidden_state[:, 1:]          # drop CLS
        h = h.numpy().reshape(len(chunk), GRID[0] * GRID[1], 384)
        patches[s : s + len(chunk)] = h.astype(np.float16)
        pooled[s : s + len(chunk)] = h.mean(axis=1)
        if log_every and (s // batch) % max(1, log_every // batch) == 0 and s:
            done = s + len(chunk)
            el = time.time() - t0
            print(f"    {done}/{n} frames  {el:.0f}s  eta {el / done * (n - done):.0f}s", flush=True)
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    pooled /= np.maximum(norms, 1e-12)
    return pooled, patches


def cache_paths(cache_dir: str, seq: str, stride: int):
    tag = f"{seq}_s{stride}"
    return (
        os.path.join(cache_dir, f"pooled_{tag}.npy"),
        os.path.join(cache_dir, f"patch_{tag}.npy"),
    )


def encode_cached(seq_dir, seq, stride, cache_dir, model_dir, batch):
    pooled_p, patch_p = cache_paths(cache_dir, seq, stride)
    if os.path.exists(pooled_p) and os.path.exists(patch_p):
        pooled = np.load(pooled_p)
        patches = np.load(patch_p, mmap_mode="r")
        if patches.shape[0] == pooled.shape[0]:
            print(f"    cache hit: {patches.shape[0]} frames", flush=True)
            return pooled, patches
    paths = list_frames(seq_dir)[::stride]
    print(f"    encoding {len(paths)} frames with DINOv2-S ...", flush=True)
    pooled, patches = encode(paths, model_dir, batch=batch)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(pooled_p, pooled)
    np.save(patch_p, patches)
    return pooled, patches


# ------------------------------------------------------------------- candidates
def heading_from_traj(traj: np.ndarray) -> np.ndarray:
    """Planar heading (rad) from a trajectory, by central differences."""
    traj = np.asarray(traj, dtype=float)
    d = np.gradient(traj[:, :2], axis=0)
    return np.arctan2(d[:, 1], d[:, 0])


def wrap_deg(a: np.ndarray) -> np.ndarray:
    return (a + 180.0) % 360.0 - 180.0


def mine_candidates(pooled, gt, stride, topk, arc_min, radius, yaw=None, max_heading=60.0):
    """Top-k earlier frames per query; returns (qi, cj, cosine, label).

    ``yaw`` (per sampled frame) enables the deployed orientation gate: a
    candidate is only considered when ``|dpsi| <= max_heading``.  The streak
    gate cannot be evaluated on strided samples and is left out, so the
    candidate population is a superset of what the deployed conjunction sees.
    """
    n = len(pooled)
    arc = vpr.arc_length(gt)
    gt_sub = gt[::stride][:n]
    arc_sub = arc[::stride][:n]
    sim = pooled @ pooled.T
    sep = np.abs(arc_sub[:, None] - arc_sub[None, :])
    ok = sep >= arc_min
    if yaw is not None:
        dpsi = np.abs(wrap_deg(np.degrees(yaw[:, None] - yaw[None, :])))
        ok &= dpsi <= max_heading
    np.fill_diagonal(ok, False)
    qi, cj, cs = [], [], []
    for i in range(n):
        cand = np.flatnonzero(ok[i])
        if cand.size == 0:
            continue
        k = min(topk, cand.size)
        top = cand[np.argpartition(-sim[i, cand], k - 1)[:k]]
        top = top[np.argsort(-sim[i, top])]
        qi.append(np.full(k, i))
        cj.append(top)
        cs.append(sim[i, top])
    if not qi:
        z = np.zeros(0, dtype=int)
        return z, z, np.zeros(0), np.zeros(0, dtype=bool), np.zeros(0)
    qi = np.concatenate(qi)
    cj = np.concatenate(cj)
    cs = np.concatenate(cs).astype(np.float32)
    dist = np.linalg.norm(gt_sub[qi] - gt_sub[cj], axis=1)
    return qi, cj, cs, dist < radius, dist


def patch_scores(patches, qi, cj, batch=256):
    """Per-pair patch agreement at 0.9, its p90 and mean, in chunks."""
    m = len(qi)
    frac = np.empty(m, dtype=np.float32)
    p90 = np.empty(m, dtype=np.float32)
    pmean = np.empty(m, dtype=np.float32)
    for s in range(0, m, batch):
        i = qi[s : s + batch]
        j = cj[s : s + batch]
        a = patches[i].astype(np.float32)
        b = patches[j].astype(np.float32)
        a /= np.maximum(np.linalg.norm(a, axis=2, keepdims=True), 1e-12)
        b /= np.maximum(np.linalg.norm(b, axis=2, keepdims=True), 1e-12)
        cos = (a * b).sum(axis=2)
        frac[s : s + batch] = (cos > 0.9).mean(axis=1)
        p90[s : s + batch] = np.percentile(cos, 90, axis=1)
        pmean[s : s + batch] = cos.mean(axis=1)
    return frac, p90, pmean


# ---------------------------------------------------------------------- metrics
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
    """Precision/recall of the rule ``score >= thr``."""
    acc = scores >= thr
    tp = int(np.sum(acc & labels))
    n_pos = int(np.sum(labels))
    n_acc = int(np.sum(acc))
    return {
        "threshold": round(float(thr), 3),
        "n_accepted": n_acc,
        "tp": tp,
        "precision": round(tp / n_acc, 4) if n_acc else None,
        "recall": round(tp / n_pos, 4) if n_pos else None,
    }


def cascade_scores(cos, patch, floor=0.90):
    """Patch score with every candidate below the cosine floor pushed to ``-1``.

    Sweeping a threshold over this vector is the precision--recall curve of the
    two-stage rule "cosine >= floor, then patch agreement >= tau", scored
    against all positives of the population (so the recall cost of the first
    stage stays visible in the curve).
    """
    return np.where(np.asarray(cos) >= floor, np.asarray(patch, dtype=np.float64), -1.0)


def describe(scores, labels):
    pos = scores[labels]
    neg = scores[~labels]
    out = {"pos": None, "neg": None}
    for tag, arr in (("pos", pos), ("neg", neg)):
        if arr.size:
            out[tag] = {
                "n": int(arr.size),
                "median": round(float(np.median(arr)), 4),
                "mean": round(float(arr.mean()), 4),
                "p10": round(float(np.percentile(arr, 10)), 4),
                "p90": round(float(np.percentile(arr, 90)), 4),
            }
    return out


def shortlist_recall(qi, scores, labels, ks=(1, 5)):
    """Recall@k over per-query shortlists when the shortlist is re-ranked by ``scores``.

    A query counts as a hit at ``k`` if any of its top-``k`` candidates (ordered
    by ``scores``) is a true revisit.  Queries whose shortlist holds no positive
    at all are excluded from the denominator, the convention of the
    sequence-level audit in Table III.
    """
    scores = np.asarray(scores, dtype=float)
    order = np.lexsort((-scores, qi))
    qi_s, lab_s = qi[order], np.asarray(labels)[order]
    bounds = np.flatnonzero(np.r_[True, qi_s[1:] != qi_s[:-1], True])
    n_eval = 0
    hits = {k: 0 for k in ks}
    for a, b in zip(bounds[:-1], bounds[1:]):
        y = lab_s[a:b]
        if not y.any():
            continue
        n_eval += 1
        for k in ks:
            if y[:k].any():
                hits[k] += 1
    return {
        "n_queries": int(n_eval),
        "recall": {str(k): (round(hits[k] / n_eval, 4) if n_eval else None) for k in ks},
    }


# ------------------------------------------------------------------------ plots
RESID_BINS = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 10.0)]


def residual_profile(dist, frac, labels, bins=RESID_BINS):
    """Median patch agreement of true revisits as a function of the GT residual.

    The statistic is row-aligned, so it is a same-viewpoint test: this profile
    shows where in the residual axis it actually fires.
    """
    rows = []
    for lo, hi in bins:
        m = labels & (dist >= lo) & (dist < hi)
        n = int(m.sum())
        if n < 3:
            rows.append({"lo": lo, "hi": hi, "n": n, "median": None, "p25": None, "p75": None})
            continue
        v = 100.0 * frac[m]
        rows.append(
            {
                "lo": lo,
                "hi": hi,
                "n": n,
                "median": round(float(np.median(v)), 3),
                "p25": round(float(np.percentile(v, 25)), 3),
                "p75": round(float(np.percentile(v, 75)), 3),
            }
        )
    return rows


def make_figure(pool_block, per_seq, path, profile=None, floor=0.90):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.2,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))

    ax = axes[0]
    if profile:
        xs, med, lo, hi, ns = [], [], [], [], []
        for row in profile:
            if row["median"] is None:
                continue
            xs.append(0.5 * (row["lo"] + row["hi"]))
            med.append(row["median"])
            lo.append(row["median"] - row["p25"])
            hi.append(row["p75"] - row["median"])
            ns.append(row["n"])
        xs = np.array(xs)
        med = np.array(med)
        ax.errorbar(
            xs, med, yerr=[lo, hi], fmt="o-", color="C3", ms=1.2, lw=1.0, capsize=2,
            elinewidth=0.7, label="median and IQR",
        )
        for x, y, n in zip(xs, med, ns):
            dy = 7 if y < 8 else -13
            ax.annotate(f"{n}", (x, y), textcoords="offset points", xytext=(0, dy),
                        ha="center", fontsize=6, color="0.35")
        ax.set_xlabel("ground-truth residual of the pair (m)")
        ax.set_ylabel("patch agreement of true revisits (%)")
        ax.set_xlim(0, 10.5)
        ax.set_ylim(0, 60)
        ax.grid(alpha=0.25, lw=0.4)

    ax = axes[1]
    labels, prec_cos, prec_patch, rec_cos, rec_patch = [], [], [], [], []
    for s, b in per_seq.items():
        if b["n_pos"] == 0:
            continue
        op_cos = [o for o in b["operating_points"]["pooled"] if abs(o["threshold"] - 0.94) < 1e-6]
        op_pat = [o for o in b["operating_points"].get("cascade_094", []) if abs(o["threshold"] - 0.10) < 1e-6]
        if not op_cos or not op_pat:
            continue
        labels.append(SHORT[s])
        prec_cos.append(op_cos[0]["precision"] or 0.0)
        rec_cos.append(op_cos[0]["recall"] or 0.0)
        prec_patch.append(op_pat[0]["precision"] or 0.0)
        rec_patch.append(op_pat[0]["recall"] or 0.0)
    if labels:
        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, prec_cos, w, color="C0", label=r"cosine $\geq$ 0.94")
        ax.bar(
            x + w / 2, prec_patch, w, color="C3",
            label=r"$+$ patch $\geq$ 0.10",
        )
        for xi, (pc, rc, pp, rp) in enumerate(zip(prec_cos, rec_cos, prec_patch, rec_patch)):
            ax.text(xi - w / 2, pc + 0.02, f"R={100 * rc:.0f}%", ha="center", fontsize=5.5, color="0.25")
            ax.text(xi + w / 2, pp + 0.02, f"R={100 * rp:.0f}%", ha="center", fontsize=5.5, color="0.25")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("precision of accepted candidates")
        ax.set_ylim(0, 1.15)
        ax.grid(alpha=0.25, lw=0.4, axis="y")
        ax.legend(loc="upper left", frameon=False)

    fig.tight_layout(pad=0.4)
    fig.savefig(path, pad_inches=0.02)
    plt.close(fig)


# ------------------------------------------------------------------------- main
def main(argv=None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames-root", default=r"D:\NLM_2026\data_1128\NLM_Repro_Assets_20261128\datasets")
    ap.add_argument("--bundle-root", default=r"D:\bilm_tip\assets\repro_assets\datasets")
    ap.add_argument("--model", default=r"D:\NLM_2026\dinov2-small")
    ap.add_argument("--cache-dir", default=r"D:\bilm_tip\cache\patch_verify")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--radius", type=float, default=10.0)
    ap.add_argument("--arc-min", type=float, default=50.0)
    ap.add_argument("--cos-floor", type=float, default=0.90,
                    help="cosine floor of the two-stage cascade")
    ap.add_argument("--max-heading", type=float, default=60.0,
                    help="orientation gate in degrees; >=180 disables it")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seqs", default=",".join(SEQ_ORDER))
    ap.add_argument("--json", default=os.path.join(here, "results_patch_verify.json"))
    ap.add_argument("--md", default=os.path.join(here, "PR_PATCH.md"))
    ap.add_argument("--fig", default=os.path.join(here, "fig_pr_patch.pdf"))
    ap.add_argument("--pairs-dir", default=os.path.join(here, "pairs"))
    args = ap.parse_args(argv)
    os.makedirs(args.pairs_dir, exist_ok=True)

    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    out = {
        "config": {
            "frames_root": os.path.abspath(args.frames_root),
            "model": os.path.abspath(args.model),
            "image_size": list(IMG),
            "patch_grid": list(GRID),
            "stride": args.stride,
            "topk": args.topk,
            "radius_m": args.radius,
            "arc_min_m": args.arc_min,
            "patch_threshold": 0.9,
            "cos_floor": args.cos_floor,
            "max_heading_deg": args.max_heading,
            "gates_applied": ["arc>=%.0f m" % args.arc_min]
            + ([] if args.max_heading >= 180 else ["|dpsi|<=%.0f deg" % args.max_heading])
            + ["streak not evaluated (strided samples)"],
        },
        "cross_check": {},
        "sequences": {},
    }
    all_scores = {"pooled": [], "patch": [], "patch_p90": [], "cascade": [], "cascade_094": []}
    all_labels = []
    all_q = []
    all_dist = []
    all_frac = []
    q_offset = 0

    for seq in seqs:
        seq_dir = os.path.join(args.frames_root, seq)
        print(f"[patch] {seq}", flush=True)
        gt = seqio.load_ground_truth(seq_dir)
        if gt is None:
            print("    skipped: no ground_truth.txt", flush=True)
            continue
        pooled, patches = encode_cached(
            seq_dir, seq, args.stride, args.cache_dir, args.model, args.batch
        )
        n_sub = len(pooled)
        if len(gt) < n_sub * args.stride:
            print(f"    WARNING: gt has {len(gt)} rows for {n_sub} sampled frames", flush=True)
        print(f"    {n_sub} frames, {patches.shape[1]} patches x {patches.shape[2]}", flush=True)

        # heading for the orientation gate: EKF pose when available, else GT
        yaw = None
        if args.max_heading < 180.0:
            pose = seqio.load_fusion_pose(seq_dir)
            if pose is None or len(pose) < n_sub * args.stride:
                pose = gt
            yaw = heading_from_traj(pose[:: args.stride][:n_sub])

        # cross-check against the shipped embeddings
        shipped_p = os.path.join(args.bundle_root, seq, "slam_results", "pr_dinov2s.npy")
        if os.path.exists(shipped_p):
            shipped = np.load(shipped_p).astype(np.float32)
            idx = np.arange(n_sub) * args.stride
            idx = idx[idx < len(shipped)]
            shipped_u = shipped[idx] / np.maximum(np.linalg.norm(shipped[idx], axis=1, keepdims=True), 1e-12)
            cos_self = np.sum(shipped_u * pooled[: len(idx)], axis=1)
            out["cross_check"][SHORT[seq]] = {
                "n": int(len(idx)),
                "min_cos_vs_shipped": round(float(cos_self.min()), 5),
                "median_cos_vs_shipped": round(float(np.median(cos_self)), 5),
            }
            print(f"    cross-check vs pr_dinov2s.npy: min cos {cos_self.min():.4f}", flush=True)

        qi, cj, cs, lab, dist = mine_candidates(
            pooled, gt, args.stride, args.topk, args.arc_min, args.radius,
            yaw=yaw, max_heading=args.max_heading,
        )
        frac, p90, pmean = patch_scores(patches, qi, cj)
        print(
            f"    {len(qi)} candidates, {int(lab.sum())} positives "
            f"(pooled>={0.94}: {int(((cs >= 0.94) & lab).sum())} TP)",
            flush=True,
        )

        per_pair = np.rec.fromarrays(
            [qi, cj, dist, cs, lab.astype(np.int8), frac, p90, pmean],
            names="qi,cj,dist_m,cos,label,frac090,p90,pmean",
        )
        np.savetxt(
            os.path.join(args.pairs_dir, f"{SHORT[seq]}.csv"),
            np.column_stack([per_pair[n] for n in per_pair.dtype.names]),
            delimiter=",", header=",".join(per_pair.dtype.names), comments="", fmt="%.6g",
        )

        sl = {
            "pooled": cs,
            "patch": frac,
            "patch_p90": p90,
            "cascade": cascade_scores(cs, frac, floor=args.cos_floor),
            "cascade_094": cascade_scores(cs, frac, floor=0.94),
        }
        blk = {
            "status": "ok",
            "n_frames_sampled": int(n_sub),
            "n_queries": int(len(np.unique(qi))),
            "n_candidates": int(len(qi)),
            "n_pos": int(lab.sum()),
            "ap": {},
            "curves": {},
            "shortlist": {},
            "operating_points": {},
            "score_stats": {},
        }
        for key, sc in sl.items():
            sb = score_block(sc, lab)
            blk["ap"][key] = sb["ap"]
            blk["curves"][key] = sb["curve"]
            blk["score_stats"][key] = describe(sc, lab)
            blk["shortlist"][key] = shortlist_recall(qi, sc, lab, ks=(1, 5))
        if blk["score_stats"]["patch"]["pos"] is not None:
            blk["score_stats"]["patch"]["pos"].pop("values", None)
        if blk["score_stats"]["patch"]["neg"] is not None:
            blk["score_stats"]["patch"]["neg"].pop("values", None)

        # deployed thresholds as explicit operating points
        gates = {"pooled": [0.90, 0.94], "patch": [0.05, 0.10, 0.15, 0.20]}
        for key, thrs in gates.items():
            blk["operating_points"][key] = [operating_point(sl[key], lab, t) for t in thrs]
        blk["operating_points"]["cascade_094"] = [
            operating_point(sl["cascade_094"], lab, t) for t in (0.05, 0.10, 0.15, 0.20)
        ]
        blk["residual_profile"] = residual_profile(dist, frac, lab)
        keep = cs >= 0.90
        if keep.sum() and lab[keep].sum():
            two = score_block(frac[keep], lab[keep])
            blk["two_stage_pooled_090"] = {
                "n_kept": int(keep.sum()),
                "n_pos_kept": int(lab[keep].sum()),
                "ap_patch_within_stage": two["ap"],
                "recall_ceiling": round(float(lab[keep].sum() / max(lab.sum(), 1)), 4),
            }
            blk["two_stage_curve"] = two["curve"]
        else:
            blk["two_stage_pooled_090"] = None

        out["sequences"][seq] = blk
        for key in all_scores:
            all_scores[key].append(sl[key])
        all_labels.append(lab)
        all_q.append(qi + q_offset)
        all_dist.append(dist)
        all_frac.append(frac)
        q_offset += n_sub + 10

    if all_labels:
        sc = {k: np.concatenate(v) for k, v in all_scores.items()}
        lab = np.concatenate(all_labels)
        all_q = np.concatenate(all_q)
        pool = {}
        for key in sc:
            b = score_block(sc[key], lab)
            pool[key] = {"ap": b["ap"], "n_pos": b["n_pos"], "n_total": b["n_total"], "curve": b["curve"]}
        pool["operating_points"] = {
            "pooled": [operating_point(sc["pooled"], lab, t) for t in (0.90, 0.94)],
            "patch": [operating_point(sc["patch"], lab, t) for t in (0.05, 0.10, 0.15, 0.20)],
            "cascade_094": [operating_point(sc["cascade_094"], lab, t) for t in (0.05, 0.10, 0.15, 0.20)],
        }
        pool["shortlist"] = {
            key: shortlist_recall(all_q, sc[key], lab, ks=(1, 5)) for key in sc
        }
        # AP is a within-sequence ranking statistic: averaging it over
        # concatenated sequences would rank a CARLA cosine against a KITTI one,
        # so the aggregate is the macro mean over sequences with true edges.
        macro = {}
        for key in sc:
            vals = [
                b["ap"][key]
                for b in out["sequences"].values()
                if b["n_pos"] > 0 and b["ap"].get(key) is not None
            ]
            macro[key] = round(float(np.mean(vals)), 4) if vals else None
        pool["ap_macro"] = macro
        pool["ap_macro_note"] = "mean over sequences with at least one true edge"
        pool["residual_profile"] = residual_profile(
            np.concatenate(all_dist), np.concatenate(all_frac), lab
        )
        out["pooled"] = pool

        if "patch" in pool:
            try:
                make_figure(pool, out["sequences"], args.fig, profile=pool["residual_profile"],
                            floor=args.cos_floor)
                out["figure"] = os.path.abspath(args.fig)
            except Exception as exc:  # pragma: no cover - plotting is optional
                print(f"  figure skipped: {exc}", flush=True)

    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    write_markdown(out, args.md)

    for seq, b in out["sequences"].items():
        f3 = lambda v: "  –  " if v is None else f"{v:.3f}"
        print(
            f"  {SHORT[seq]:8s} cand {b['n_candidates']:6d} pos {b['n_pos']:5d}  "
            f"AP pooled {f3(b['ap']['pooled'])}  patch {f3(b['ap']['patch'])}  "
            f"casc {f3(b['ap']['cascade_094'])}",
            flush=True,
        )
    if "pooled" in out:
        p = out["pooled"]
        f3 = lambda v: "–" if v is None else f"{v:.3f}"
        print(
            f"  pooled   AP: pooled {f3(p['pooled']['ap'])}  patch {f3(p['patch']['ap'])}  "
            f"cascade {f3(p['cascade_094']['ap'])}",
            flush=True,
        )
    print(f"written: {args.json}\nwritten: {args.md}", flush=True)
    return 0


def write_markdown(out: dict, path: str) -> None:
    L = []
    cfg = out["config"]
    L.append("# Patch-agreement verifier: precision--recall on re-encoded frames\n")
    L.append("Generated by `experiments/patch_verify/run_patch_verify.py`.")
    L.append(
        f"Frames sampled every {cfg['stride']} frames, resized to {cfg['image_size'][0]}x{cfg['image_size'][1]}, "
        f"encoded by DINOv2-S (patch grid {cfg['patch_grid'][0]}x{cfg['patch_grid'][1]}); "
        f"top-{cfg['topk']} candidates per query with arc separation >= {cfg['arc_min_m']:.0f} m; "
        f"positive iff ground-truth distance < {cfg['radius_m']:.0f} m.\n"
    )

    L.append("## 1. Average precision\n")
    L.append("| Sequence | Candidates | Positives | AP pooled | AP patch | AP $p_{90}$ | AP cascade |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for seq, b in out["sequences"].items():
        f = lambda v: "–" if v is None else f"{v:.3f}"
        L.append(
            f"| {SHORT[seq]} | {b['n_candidates']} | {b['n_pos']} | "
            f"{f(b['ap']['pooled'])} | {f(b['ap']['patch'])} | {f(b['ap']['patch_p90'])} | "
            f"{f(b['ap'].get('cascade'))} |"
        )
    if out.get("pooled"):
        p = out["pooled"]
        m = p.get("ap_macro") or {}
        L.append(
            f"| **macro** | – | – | "
            f"{m.get('pooled', float('nan')):.3f} | {m.get('patch', float('nan')):.3f} | "
            f"{m.get('patch_p90', float('nan')):.3f} | {m.get('cascade', float('nan')):.3f} |"
        )
        L.append("\nmacro = mean AP over the sequences with at least one true edge (Town05, Town07,")
        L.append("KITTI 07); AP is a within-sequence ranking statistic, so sequences are not pooled\n")

    L.append("\n## 2. Shortlist re-ranking (recall@k over the top-10 shortlist)\n")
    L.append("Each query's shortlist is its top-10 candidates by pooled cosine; the list is then")
    L.append("re-ordered by the verifier score and recall@1/5 recomputed. Queries with no positive")
    L.append("in the shortlist are excluded from the denominator.\n")
    L.append("| Sequence | Queries | R@1 pooled | R@5 pooled | R@1 patch | R@5 patch |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for seq, b in out["sequences"].items():
        s = b.get("shortlist") or {}
        if "pooled" not in s:
            L.append(f"| {SHORT[seq]} | – | – | – | – | – |")
            continue
        p, q = s["pooled"], s["patch"]
        f = lambda v: "–" if v is None else f"{100.0 * v:.1f}"
        L.append(
            f"| {SHORT[seq]} | {p['n_queries']} | {f(p['recall']['1'])} | {f(p['recall']['5'])} | "
            f"{f(q['recall']['1'])} | {f(q['recall']['5'])} |"
        )
    if out.get("pooled", {}).get("shortlist"):
        p = out["pooled"]["shortlist"]["pooled"]
        q = out["pooled"]["shortlist"]["patch"]
        f = lambda v: "–" if v is None else f"{100.0 * v:.1f}"
        L.append(
            f"| **all** | {p['n_queries']} | {f(p['recall']['1'])} | {f(p['recall']['5'])} | "
            f"{f(q['recall']['1'])} | {f(q['recall']['5'])} |"
        )

    L.append("\n## 3. Operating points (all sequences)\n")
    if out.get("pooled"):
        L.append("| Rule | Accepted | TP | Precision | Recall |")
        L.append("|---|---:|---:|---:|---:|")
        for key, name in (("pooled", "pooled cosine"), ("patch", "patch agreement")):
            for op in out["pooled"]["operating_points"][key]:
                p = "–" if op["precision"] is None else f"{op['precision']:.3f}"
                r = "–" if op["recall"] is None else f"{op['recall']:.3f}"
                L.append(
                    f"| {name} >= {op['threshold']:.2f} | {op['n_accepted']} | {op['tp']} | {p} | {r} |"
                )

    L.append("\n## 4. Score separation (patch agreement, %)\n")
    L.append("| Sequence | Pos median | Pos p10–p90 | Neg median | Neg p10–p90 |")
    L.append("|---|---:|---:|---:|---:|")
    for seq, b in out["sequences"].items():
        s = b["score_stats"]["patch"]
        if s["pos"] and s["neg"]:
            L.append(
                f"| {SHORT[seq]} | {s['pos']['median']:.1f} | {s['pos']['p10']:.1f}–{s['pos']['p90']:.1f} | "
                f"{s['neg']['median']:.1f} | {s['neg']['p10']:.1f}–{s['neg']['p90']:.1f} |"
            )
        else:
            L.append(f"| {SHORT[seq]} | – | – | – | – |")

    if out.get("cross_check"):
        L.append("\n## 5. Agreement versus ground-truth residual (true revisits only)\n")
    L.append("Median patch agreement (%), with the interquartile range, of the true revisits in each")
    L.append("residual bin. The statistic is row-aligned, so it is a same-viewpoint test.\n")
    if out.get("pooled", {}).get("residual_profile"):
        L.append("| Residual (m) | n | median | p25 | p75 |")
        L.append("|---|---:|---:|---:|---:|")
        for row in out["pooled"]["residual_profile"]:
            if row["median"] is None:
                L.append(f"| {row['lo']:.0f}–{row['hi']:.0f} | {row['n']} | – | – | – |")
            else:
                L.append(
                    f"| {row['lo']:.0f}–{row['hi']:.0f} | {row['n']} | {row['median']:.2f} | "
                    f"{row['p25']:.2f} | {row['p75']:.2f} |"
                )

    L.append("\n## 6. Re-extraction check against the shipped embeddings\n")
    L.append("| Sequence | Frames | min cosine | median cosine |")
    L.append("|---|---:|---:|---:|")
    for k, v in out["cross_check"].items():
        L.append(f"| {k} | {v['n']} | {v['min_cos_vs_shipped']:.5f} | {v['median_cos_vs_shipped']:.5f} |")
    L.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


if __name__ == "__main__":
    raise SystemExit(main())
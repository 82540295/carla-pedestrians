"""KITTI odometry as an external, image-only audit of the verification gate.

The paper's sequences are CARLA drives plus one KITTI log, all collected in this
project.  A TIP reviewer will want the audit reproduced on public data that was
never touched while the method was designed, so this script runs the same
protocol on KITTI odometry sequences 00/05/06 straight from the official
grayscale archive:

  * recall@1/5/10 of the retrieval front ends, with the same ``min_arc`` and
    10 m positivity radius as ``run_descriptor_compare.py``;
  * when ``--patch`` is given, the patch-agreement verifier on the top-20
    candidates per query, reported as AP of cosine / patch / cascade plus the
    operating points the paper calibrates on Town07.

Nothing here reads CARLA files or SLAM output: poses come from
``poses/<seq>.txt``, frames from ``sequences/<seq>/image_0``.

    python experiments/vpr_external/run_kitti_odometry.py \
        --root D:/bilm_tip/data/kitti_odom/dataset --sequences 00 05 06 --patch
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))                      # descriptors
sys.path.insert(0, str(HERE.parent / "patch_verify"))   # shared pair machinery

import numpy as np  # noqa: E402

from bilm import stats, vpr  # noqa: E402
from descriptors import build  # noqa: E402

from run_patch_verify import (  # noqa: E402
    cascade_scores,
    mine_candidates,
    operating_point,
    patch_scores,
    score_block,
)


def _log(msg: str) -> None:
    print(msg, flush=True)


def list_frames(seq_dir: str, stride: int = 1) -> list:
    names = [f for f in os.listdir(seq_dir) if f.endswith(".png")]
    names.sort(key=lambda f: int(Path(f).stem))
    return [os.path.join(seq_dir, f) for f in names[::stride]]


def load_poses(path: str) -> np.ndarray:
    """KITTI pose file: one 3x4 matrix per line, row-major."""
    mats = np.loadtxt(path).reshape(-1, 3, 4)
    return mats[:, :, 3].astype(np.float64)          # translations


def cached_embedding(name: str, enc, frames: list, args) -> np.ndarray:
    cache_dir = Path(args.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"kitti_{Path(frames[0]).parent.parent.name}_s{args.stride}_{name}"
    p = cache_dir / f"{tag}.npy"
    if p.exists():
        arr = np.load(p)
        if arr.shape[0] == len(frames):
            _log(f"    {name:12s} cached ({arr.shape[0]} x {arr.shape[1]})")
            return arr
    emb, _ = enc.encode(frames, batch=args.batch, want_patches=False, log=_log)
    np.save(p, emb)
    return emb


def cached_patches(name: str, enc, frames: list, args) -> np.ndarray:
    cache_dir = Path(args.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"kitti_{Path(frames[0]).parent.parent.name}_s{args.stride}_{name}"
    p = cache_dir / f"{tag}_patch.npy"
    if p.exists():
        arr = np.load(p, mmap_mode="r")
        if arr.shape[0] == len(frames):
            _log(f"    {name:12s} patches cached ({arr.shape[0]} x {arr.shape[1]})")
            return arr
    _, patches = enc.encode(frames, batch=args.batch, want_patches=True, log=_log)
    np.save(p, patches)
    return patches


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=r"D:/bilm_tip/data/kitti_odom/dataset")
    ap.add_argument("--sequences", nargs="+", default=["00", "05", "06"])
    ap.add_argument("--descriptors", nargs="+", default=["dinov2s"])
    ap.add_argument("--dinov2", default=r"D:/NLM_2026/dinov2-small")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--arc-min", type=float, default=50.0)
    ap.add_argument("--radius", type=float, default=10.0)
    ap.add_argument("--cache", default=r"D:/bilm_tip/cache/vpr_external")
    ap.add_argument("--patch", action="store_true",
                    help="also score the patch-agreement verifier on the shortlists")
    ap.add_argument("--gate-on", nargs="+", default=None,
                    help="front ends whose shortlists the verifier is scored on (default: all)")
    ap.add_argument("--out", default=str(HERE))
    args = ap.parse_args(argv)

    encoders = {name: build(name, args.dinov2) for name in args.descriptors}
    out = {"protocol": {
        "root": os.path.abspath(args.root),
        "stride": args.stride,
        "min_arc_m": args.arc_min,
        "radius_m": args.radius,
        "topk": args.topk,
        "sources": "KITTI odometry grayscale (official), sequences %s" % ",".join(args.sequences),
    }, "sequences": {}}

    for seq in args.sequences:
        seq_dir = os.path.join(args.root, "sequences", seq)
        pose_p = os.path.join(args.root, "poses", f"{seq}.txt")
        if not (os.path.isdir(seq_dir) and os.path.exists(pose_p)):
            _log(f"  skip {seq} (missing frames or poses)")
            continue
        frames = list_frames(os.path.join(seq_dir, "image_0"), args.stride)
        gt_all = load_poses(pose_p)
        gt = gt_all[:: args.stride][: len(frames)]
        gt2 = gt[:, [0, 2]]                      # ground plane, camera-forward z
        arc = vpr.arc_length(gt2)
        _log(f"  {seq}: {len(frames)} frames, {arc[-1]:.0f} m of trajectory")

        blk = {"n_frames": int(len(frames)), "path_m": round(float(arc[-1]), 1),
               "descriptors": {}}
        for name, enc in encoders.items():
            t0 = time.time()
            emb = cached_embedding(name, enc, frames, args)
            r = vpr.temporal_retrieval(emb, gt2, arc, min_arc=args.arc_min,
                                       radius=args.radius)
            blk["descriptors"][name] = {
                "dim": int(emb.shape[1]),
                "recall": {str(k): round(float(v), 4) for k, v in r["recall"].items()},
                "n_queries": int(r["n_queries"]),
                "seconds": round(time.time() - t0, 1),
            }
            _log(f"    {name:12s} R@1/5/10 = "
                 + " / ".join(f"{v:.1%}" for v in r["recall"].values()))

        if args.patch:
            enc = encoders.get("dinov2s")
            if enc is None:
                _log("    --patch needs dinov2s in --descriptors; skipped")
            else:
                patches = cached_patches("dinov2s", enc, frames, args)
                blk["patch"] = {}
                for name in args.gate_on or list(encoders):
                    if name not in encoders:
                        _log(f"    patch on {name}: not encoded, skipped")
                        continue
                    emb = cached_embedding(name, encoders[name], frames, args)
                    pooled = vpr.normalize_rows(emb)
                    qi, cj, cs, lab, dist = mine_candidates(
                        pooled, gt2, 1, args.topk, args.arc_min, args.radius
                    )
                    frac, p90, pmean = patch_scores(patches, qi, cj)
                    key = "dinov2s" if name == "dinov2s" else name
                    blk["patch"][key] = {
                        "n_candidates": int(len(qi)),
                        "n_pos": int(lab.sum()),
                        "ap_cosine": score_block(cs, lab)["ap"],
                        "ap_patch": score_block(frac, lab)["ap"],
                        "ap_patch_p90": score_block(p90, lab)["ap"],
                        "ap_cascade": score_block(cascade_scores(cs, frac, floor=0.90), lab)["ap"],
                        "median_agreement_true": float(np.median(frac[lab])) if lab.any() else 0.0,
                        "median_agreement_false": float(np.median(frac[~lab])) if (~lab).any() else 0.0,
                        "operating_points": {
                            "cos>=0.90": operating_point(cs, lab, 0.90),
                            "cos>=0.94": operating_point(cs, lab, 0.94),
                            "patch>=0.2": operating_point(frac, lab, 0.20),
                            "cos>=0.90+patch>=0.2": operating_point(
                                cascade_scores(cs, frac, floor=0.90), lab, 0.20),
                        },
                    }
                    _log("    patch on %-10s AP cos %.3f patch %.3f cascade %.3f "
                         "(agree %.3f/%.3f, %d pairs, %d pos)"
                         % (name, blk["patch"][key]["ap_cosine"] or 0,
                            blk["patch"][key]["ap_patch"] or 0,
                            blk["patch"][key]["ap_cascade"] or 0,
                            blk["patch"][key]["median_agreement_true"],
                            blk["patch"][key]["median_agreement_false"],
                            len(qi), int(lab.sum())))

                    pairs_p = os.path.join(args.out, "pairs_kitti", f"{seq}{'' if name == 'dinov2s' else '_' + name}.csv")
                    os.makedirs(os.path.dirname(pairs_p), exist_ok=True)
                    np.savetxt(pairs_p,
                               np.stack([qi, cj, dist, cs, lab.astype(float), frac, p90, pmean], 1),
                               delimiter=",", header="qi,cj,dist_m,cos,label,frac090,p90,pmean",
                               comments="", fmt="%.6f")

        out["sequences"][seq] = blk

    for key in ("dinov2s",):
        vals = [b["descriptors"][key]["recall"]["10"] for b in out["sequences"].values()
                if key in b["descriptors"]]
        if vals:
            out[f"r10_macro_{key}"] = round(float(np.mean(vals)), 4)

    dst = os.path.join(args.out, "results_kitti_odometry.json")
    with open(dst, "w") as fh:
        json.dump(out, fh, indent=2)
    _log(f"wrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
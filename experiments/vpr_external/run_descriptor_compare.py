"""Compare the frozen DINOv2-S descriptor against trained VPR descriptors.

Two protocols share one metric implementation:

``--protocol sequences``
    The six sequences of the paper, every ``--stride`` frames, ``temporal_retrieval``
    (past frames at least 50 m back, positive within 10 m).  Every descriptor is
    scored on exactly the same frame subset, so the numbers are comparable to
    Table IV of the manuscript up to the subsampling.  The DINOv2-S pass is also
    checked against the shipped ``slam_results/pr_dinov2s.npy`` to prove the
    re-encoding is faithful.

``--protocol nordland``
    Cross-season retrieval on the Nordland route (see ``fetch_nordland.py``):
    gallery = one season, query = another, positives = places within
    ``--tolerance`` of the query's place.  The verification stage is then scored
    on the top-10 shortlist, mirroring the CARLA analysis: cosine gate,
    patch-agreement gate, and the agreement profile against place residual.

Examples
--------
    python experiments/vpr_external/run_descriptor_compare.py --protocol sequences \
        --descriptors dinov2s cosplace eigenplaces --stride 5

    python experiments/vpr_external/run_descriptor_compare.py --protocol nordland \
        --nordland D:/bilm_tip/data/nordland --gallery spring --query fall
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bilm import seqio, sequences, vpr  # noqa: E402
from bilm.gates import patch_agreement  # noqa: E402

from descriptors import build  # noqa: E402  (same directory)


def list_frames(seq_dir: str, stride: int = 1) -> List[str]:
    names = [f for f in os.listdir(seq_dir) if f.endswith(".png") and f[:-4].isdigit()]
    names.sort(key=lambda f: int(f[:-4]))
    return [os.path.join(seq_dir, f) for f in names[::stride]]


def _log(msg: str) -> None:
    print(msg, flush=True)


# ── protocol: sequences ──────────────────────────────────────────────────────


def run_sequences(args, encoders: Dict[str, object]) -> dict:
    out = {}
    for seq in sequences.SEQUENCES:
        seq_dir = os.path.join(args.data_root, seq)
        if not os.path.isdir(seq_dir):
            _log(f"  skip {seq} (missing)")
            continue
        gt = seqio.load_ground_truth(seq_dir)
        frames = list_frames(seq_dir, args.stride)
        idx = np.arange(0, len(gt), args.stride)[: len(frames)]
        gt_s = gt[idx]
        arc = vpr.arc_length(gt_s)
        _log(f"  {sequences.short_name(seq)}: {len(frames)} frames (stride {args.stride})")
        block = {"n_frames": int(len(frames)), "stride": args.stride, "descriptors": {}}

        shipped = os.path.join(seq_dir, "slam_results", "pr_dinov2s.npy")
        block["shipped_available"] = os.path.exists(shipped)

        for name, enc in encoders.items():
            t0 = time.time()
            emb = _cached_embedding(name, enc, frames, args)
            if name == "dinov2s" and block["shipped_available"]:
                full = np.load(shipped).astype(np.float32)[idx]
                cos = float((vpr.normalize_rows(emb) * vpr.normalize_rows(full)).sum(axis=1).mean())
                block["reencode_vs_shipped_cosine"] = round(cos, 6)
            r = vpr.temporal_retrieval(emb, gt_s, arc)
            block["descriptors"][name] = {
                "dim": int(emb.shape[1]),
                "recall": {str(k): round(float(v), 4) for k, v in r["recall"].items()},
                "n_queries": int(r["n_queries"]),
                "seconds": round(time.time() - t0, 1),
            }
            _log(f"    {name:12s} R@1/5/10 = " + " / ".join(f"{v:.1%}" for v in r["recall"].values()))
        out[sequences.short_name(seq)] = block
    return out


def _cached_embedding(name: str, enc, frames: List[str], args) -> np.ndarray:
    """Encode ``frames`` once per (descriptor, sequence, stride) and reuse."""
    cache_dir = Path(args.cache or "D:/bilm_tip/cache/vpr_external")
    cache_dir.mkdir(parents=True, exist_ok=True)
    seq = Path(frames[0]).parent.name
    p = cache_dir / f"emb_{seq}_{args.stride}_{name}.npy"
    if p.exists():
        arr = np.load(p)
        if arr.shape[0] == len(frames):
            _log(f"    {name:12s} cached ({arr.shape[0]} x {arr.shape[1]})")
            return arr
    emb, _ = enc.encode(frames, batch=args.batch, want_patches=False, log=_log)
    np.save(p, emb)
    return emb


# ── protocol: nordland ──────────────────────────────────────────────────────


def _place_of(path: str) -> int:
    stem = Path(path).stem
    return int("".join(ch for ch in stem if ch.isdigit()))


def run_nordland(args, encoders: Dict[str, object]) -> dict:
    root = Path(args.nordland)
    gal_dir, qry_dir = root / args.gallery, root / args.query
    gal = sorted((p for p in gal_dir.glob("*.png")), key=_place_of)
    qry = sorted((p for p in qry_dir.glob("*.png")), key=_place_of)
    gal_place = np.array([_place_of(p) for p in gal])
    qry_place = np.array([_place_of(p) for p in qry])
    _log(f"  nordland {args.gallery}->{args.query}: gallery {len(gal)}, query {len(qry)}")
    gal_paths = [str(p) for p in gal]
    qry_paths = [str(p) for p in qry]

    out = {
        "gallery": args.gallery,
        "query": args.query,
        "n_gallery": len(gal),
        "n_query": len(qry),
        "tolerance_places": args.tolerance,
        "descriptors": {},
        "gate": {},
    }
    topk = (1, 5, 10)
    cache = {}
    for name, enc in encoders.items():
        t0 = time.time()
        ge = _cached_embedding(name, enc, gal_paths, args)
        qe = _cached_embedding(name, enc, qry_paths, args)
        cache[name] = (ge, qe)
        S = vpr.normalize_rows(qe) @ vpr.normalize_rows(ge).T
        pos = np.abs(qry_place[:, None] - gal_place[None, :]) <= args.tolerance
        hits = {k: 0 for k in topk}
        for i in range(S.shape[0]):
            order = np.argsort(-S[i])[: max(topk)]
            ok = pos[i, order]
            for k in topk:
                if ok[:k].any():
                    hits[k] += 1
        out["descriptors"][name] = {
            "dim": int(ge.shape[1]),
            "recall": {str(k): round(hits[k] / S.shape[0], 4) for k in topk},
            "seconds": round(time.time() - t0, 1),
        }
        _log(f"    {name:12s} R@1/5/10 = " + " / ".join(f"{hits[k] / S.shape[0]:.1%}" for k in topk))

    # ── verification stage on the shortlist of each requested descriptor ───────
    if args.gate:
        gp = _patch_grid(gal_paths, args)
        qpatch = _patch_grid(qry_paths, args)
        for name in args.gate_on:
            if name not in cache:
                _log(f"    gate on {name}: descriptor not encoded, skipped")
                continue
            ge, qe = cache[name]
            res = _score_gate(
                vpr.normalize_rows(qe) @ vpr.normalize_rows(ge).T,
                qpatch, gp, qry_place, gal_place, args,
            )
            out["gate" if name == "dinov2s" else f"gate_{name}"] = res
            _log(f"    gate on {name}: " + ", ".join(f"{k}={v}" for k, v in res.items() if k.startswith("cos>=0.94+")))
    return out


def _score_gate(S, qpatch, gp, qry_place, gal_place, args) -> dict:
    """Precision/recall of the gate on the top-``shortlist`` rows of ``S``."""
    cos_thr = (0.90, 0.94)
    patch_thr = (0.10, 0.15, 0.20)
    rows = []
    for i in range(S.shape[0]):
        order = np.argsort(-S[i])[: args.shortlist]
        for j in order:
            agree = patch_agreement(qpatch[i].astype(np.float32), gp[j].astype(np.float32))
            rows.append((float(S[i, j]), agree, int(abs(qry_place[i] - gal_place[j]))))
    rows = np.array(rows, dtype=np.float64)
    res = {"n_candidates": int(len(rows)), "n_positives": int((rows[:, 2] <= args.tolerance).sum())}
    for c in cos_thr:
        keep = rows[:, 0] >= c
        res[f"cos>={c}"] = _pn(rows, keep, args.tolerance)
        for p in patch_thr:
            k2 = keep & (rows[:, 1] >= p)
            res[f"cos>={c}+patch>={p}"] = _pn(rows, k2, args.tolerance)
    bins = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 10**9)]
    prof = {}
    for lo, hi in bins:
        m = (rows[:, 2] >= lo) & (rows[:, 2] < hi)
        if m.any():
            prof[f"{lo}-{hi if hi < 10**8 else '+'}"] = {
                "n": int(m.sum()),
                "median_agreement": round(float(np.median(rows[m, 1])), 4),
            }
    res["profile"] = prof
    return res


def _pn(rows: np.ndarray, keep: np.ndarray, tol: int) -> Dict[str, float]:
    tp = int((rows[keep][:, 2] <= tol).sum())
    n = int(keep.sum())
    total_pos = int((rows[:, 2] <= tol).sum())
    return {
        "accepted": n,
        "true": tp,
        "precision": round(tp / n, 4) if n else 0.0,
        "recall": round(tp / total_pos, 4) if total_pos else 0.0,
    }


def _patch_grid(paths: List[str], args) -> np.ndarray:
    """Patch tokens of the gallery, re-encoded on demand and cached on disk."""
    cache_dir = Path(args.cache or "D:/bilm_tip/cache/vpr_external")
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = f"patches_{Path(paths[0]).parent.name}_{len(paths)}.npy"
    p = cache_dir / key
    if p.exists():
        return np.load(p)
    enc = build("dinov2s", args.dinov2)
    _, patches = enc.encode(paths, batch=args.batch, want_patches=True, log=_log)
    np.save(p, patches)
    return patches


# ── reporting ───────────────────────────────────────────────────────────────


def write_markdown(res: dict, path: str) -> None:
    lines = ["# External descriptor comparison\n"]
    lines.append(
        "All descriptors are L2-normalised; scoring is cosine. Every descriptor sees the same "
        "frames, so differences are descriptor quality, not protocol.\n"
    )
    for proto, block in res["protocols"].items():
        lines.append(f"\n## {proto}\n")
        if proto == "sequences":
            lines.append("| sequence | frames | descriptor | dim | R@1 | R@5 | R@10 |")
            lines.append("|---|---:|---|---:|---:|---:|---:|")
            for seq, sb in block.items():
                for name, db in sb["descriptors"].items():
                    r = db["recall"]
                    lines.append(
                        f"| {seq} | {sb['n_frames']} | {name} | {db['dim']} | {r['1']:.1%} | {r['5']:.1%} | {r['10']:.1%} |"
                    )
        else:
            nb = block
            lines.append(f"gallery `{nb['gallery']}` ({nb['n_gallery']}) vs query `{nb['query']}` "
                         f"({nb['n_query']}), tolerance +/-{nb['tolerance_places']} places.\n")
            lines.append("| descriptor | dim | R@1 | R@5 | R@10 |")
            lines.append("|---|---:|---:|---:|---:|")
            for name, db in nb["descriptors"].items():
                r = db["recall"]
                lines.append(f"| {name} | {db['dim']} | {r['1']:.1%} | {r['5']:.1%} | {r['10']:.1%} |")
            gate_keys = [k for k in nb if k == "gate" or k.startswith("gate_")]
            for gi, gk in enumerate(gate_keys):
                g = nb[gk] or {}
                if not g:
                    continue
                whose = "DINOv2-S" if gk == "gate" else gk.replace("gate_", "the ")
                lines.append(f"\nVerification stage on the {whose} top-10 shortlist "
                             f"({g['n_candidates']} candidates, {g['n_positives']} positive):\n")
                lines.append("| operating point | accepted | true | precision | recall |")
                lines.append("|---|---:|---:|---:|---:|")
                for k, v in g.items():
                    if k == "profile" or not isinstance(v, dict):
                        continue
                    lines.append(f"| {k} | {v['accepted']} | {v['true']} | {v['precision']:.1%} | {v['recall']:.1%} |")
                if gi == 0 and g.get("profile"):
                    lines.append("\nMedian patch agreement by place residual:\n")
                    lines.append("| places apart | n | median agreement |")
                    lines.append("|---|---:|---:|")
                    for k, v in g["profile"].items():
                        lines.append(f"| {k} | {v['n']} | {v['median_agreement']:.1%} |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--protocol", choices=["sequences", "nordland"], required=True)
    ap.add_argument("--descriptors", nargs="+", default=["dinov2s"])
    ap.add_argument("--dinov2", default="D:/NLM_2026/dinov2-small")
    ap.add_argument("--data-root", default="D:/NLM_2026/data_1128/NLM_Repro_Assets_20261128/datasets")
    ap.add_argument("--nordland", default="D:/bilm_tip/data/nordland")
    ap.add_argument("--gallery", default="spring")
    ap.add_argument("--query", default="fall")
    ap.add_argument("--tolerance", type=int, default=2, help="place tolerance for a positive")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--shortlist", type=int, default=10)
    ap.add_argument("--gate", action="store_true", help="score the verification stage (nordland)")
    ap.add_argument("--gate-on", nargs="+", default=["dinov2s"],
                    help="descriptors whose shortlist the gate is scored on")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default="experiments/vpr_external")
    args = ap.parse_args(argv)

    encoders = {}
    for name in args.descriptors:
        try:
            encoders[name] = build(name, args.dinov2, threads=args.threads)
            _log(f"loaded {name} (dim {encoders[name].dim})")
        except Exception as exc:  # noqa: BLE001 - report and continue
            _log(f"SKIP {name}: {type(exc).__name__}: {exc}")

    if not encoders:
        _log("no descriptor could be loaded")
        return 1

    block = run_sequences(args, encoders) if args.protocol == "sequences" else run_nordland(args, encoders)
    res = {"protocols": {args.protocol: block}, "config": {k: v for k, v in vars(args).items()}}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.protocol if args.protocol == "sequences" else f"nordland_{args.gallery}_{args.query}"
    (out_dir / f"results_{tag}.json").write_text(json.dumps(res, indent=1))
    write_markdown(res, str(out_dir / ("DESCRIPTORS.md" if args.protocol == "sequences" else f"NORDLAND.md")))
    _log(f"wrote results_{tag}.json and markdown")
    return 0


if __name__ == "__main__":
    sys.exit(main())
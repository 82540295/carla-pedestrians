"""Does the verifier still pay off when a *trained* descriptor proposes the candidates?

``run_descriptor_compare.py`` shows CosPlace retrieves better than the frozen
DINOv2-S on the same-view sequences.  That raises the question this script
answers: is the patch-agreement verifier only useful on top of a weak retriever?

For every sequence with cached patch tokens (stride 5) we build two candidate
populations from the same frames --- top-10 shortlist per query by DINOv2-S
cosine, and by CosPlace cosine --- and score the same verifier on each:

* ``shortlist_hit``: share of queries whose top-10 contains a true edge.  A
  retriever that already surfaces the positive leaves the verifier less to fix.
* AP of cosine, patch agreement, and the cascade, per retriever.
* precision/recall at the deployed operating points (cosine 0.90/0.94, patch
  0.10/0.15/0.20) and of the ORB-inlier gate at 0.30.

Run:
    python experiments/vpr_external/run_gate_transfer.py

Reads the frame embeddings from ``--emb-cache`` (written by
``run_descriptor_compare.py``) and the patch tokens from ``--patch-cache``
(written by ``run_patch_verify.py``); writes ``results_gate_transfer.json`` and
``GATE_TRANSFER.md`` next to this file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bilm import seqio, sequences, vpr  # noqa: E402
from bilm.gates import orb_inlier_share as _gates_orb  # noqa: E402
from bilm.gates import patch_agreement  # noqa: E402
from bilm.stats import average_precision  # noqa: E402

DEFAULT_ROOT = "D:/NLM_2026/data_1128/NLM_Repro_Assets_20261128/datasets"
EMB_CACHE = "D:/bilm_tip/cache/vpr_external"
PATCH_CACHE = "D:/bilm_tip/cache/patch_verify"

COS_GATES = (0.90, 0.94)
PATCH_GATES = (0.10, 0.15, 0.20)
ORB_GATE = 0.30


def list_frames(seq_dir: str, stride: int) -> list:
    names = [f for f in os.listdir(seq_dir) if f.endswith(".png") and f[:-4].isdigit()]
    names.sort(key=lambda f: int(f[:-4]))
    return [os.path.join(seq_dir, f) for f in names[::stride]]


def _gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    return img


def orb_inlier_share(a: np.ndarray, b: np.ndarray, ratio: float = 0.75, thresh: float = 3.0) -> float:
    """Inlier share of a RANSAC homography fitted to ratio-tested ORB matches.

    Thin wrapper over :func:`bilm.gates.orb_inlier_share` (1000 features, ratio 0.75,
    8 matches minimum) --- the same implementation as ``experiments/ablation``, so the
    ORB row here and the ORB row of the ablation table are the same measurement.
    """
    return _gates_orb(a, b, ratio=ratio, ransac_thresh=thresh)


def heading_from_traj(traj: np.ndarray) -> np.ndarray:
    """Planar heading (rad) from a trajectory, by central differences."""
    traj = np.asarray(traj, dtype=float)
    d = np.gradient(traj[:, :2], axis=0)
    return np.arctan2(d[:, 1], d[:, 0])


def wrap_deg(a: np.ndarray) -> np.ndarray:
    return (a + 180.0) % 360.0 - 180.0


def build_population(
    emb: np.ndarray,
    gt: np.ndarray,
    yaw: np.ndarray | None,
    arc_min: float = 50.0,
    radius: float = 10.0,
    topk: int = 10,
    max_heading: float = 60.0,
):
    """Top-``topk`` candidates per query under the Table III geometry.

    Candidate ``j`` of query ``i`` must be at least ``arc_min`` away along the
    trajectory in either direction and, when ``yaw`` is given, within
    ``max_heading`` of the query's heading --- the deployed orientation gate.
    This is the population of ``run_patch_verify.py``, so the DINOv2-S rows
    reproduce Table III and the only difference between retrievers is the score
    used to pick the ten candidates.
    """
    n = len(emb)
    S = vpr.normalize_rows(emb) @ vpr.normalize_rows(emb).T
    arc = vpr.arc_length(gt)
    ok = np.abs(arc[:, None] - arc[None, :]) >= arc_min
    if yaw is not None:
        dpsi = np.abs(wrap_deg(np.degrees(yaw[:, None] - yaw[None, :])))
        ok &= dpsi <= max_heading
    np.fill_diagonal(ok, False)
    dist = np.linalg.norm(gt[:, None, :] - gt[None, :, :], axis=2)
    positive = dist < radius
    rows = []
    shortlist_hit = 0
    n_queries = 0
    n_with_positive = 0
    for i in range(n):
        cand = np.flatnonzero(ok[i])
        if cand.size == 0:
            continue
        # Queries without a positive stay in the population: their ten candidates are
        # all false and they are what makes the AP of Table III as low as it is.
        n_queries += 1
        has_pos = bool(positive[i, cand].any())
        n_with_positive += int(has_pos)
        k = min(topk, cand.size)
        top = cand[np.argsort(-S[i, cand])[:k]]
        if has_pos and positive[i, top].any():
            shortlist_hit += 1
        for j in top:
            rows.append((float(S[i, j]), float(dist[i, j]), int(positive[i, j]), i, int(j)))
    return np.array(rows, dtype=np.float64), n_queries, n_with_positive, shortlist_hit


def score_population(rows: np.ndarray, patches: np.ndarray, frames: list, use_orb: bool) -> dict:
    score = rows[:, 0]
    dist = rows[:, 1]
    label = rows[:, 2]
    qi = rows[:, 3].astype(int)
    cj = rows[:, 4].astype(int)

    t0 = time.time()
    agree = np.empty(len(rows), dtype=np.float64)
    for k in range(len(rows)):
        agree[k] = patch_agreement(patches[qi[k]].astype(np.float32), patches[cj[k]].astype(np.float32))
    patch_s = time.time() - t0

    out = {
        "n_pairs": int(len(rows)),
        "n_true": int(label.sum()),
        "ap_cosine": round(average_precision(score, label), 4),
        "ap_patch": round(average_precision(agree, label), 4),
        "ap_cascade": round(average_precision(score * agree, label), 4),
        "patch_seconds": round(patch_s, 1),
        "gate": {},
    }
    for c in COS_GATES:
        keep = score >= c
        out["gate"][f"cos>={c}"] = _pn(keep, label)
        for p in PATCH_GATES:
            out["gate"][f"cos>={c}+patch>={p}"] = _pn(keep & (agree >= p), label)

    if use_orb:
        t0 = time.time()
        inl = np.empty(len(rows), dtype=np.float64)
        cache = {}
        for k in range(len(rows)):
            for key, idx in (("q", qi[k]), ("g", cj[k])):
                if (key, idx) not in cache:
                    cache[(key, idx)] = _gray(frames[idx])
            inl[k] = orb_inlier_share(cache[("q", qi[k])], cache[("g", cj[k])])
        out["ap_orb"] = round(average_precision(inl, label), 4)
        out["gate"][f"orb>={ORB_GATE}"] = _pn(inl >= ORB_GATE, label)
        out["gate"][f"orb>={ORB_GATE}+patch>={PATCH_GATES[0]}"] = _pn(
            (inl >= ORB_GATE) & (agree >= PATCH_GATES[0]), label
        )
        out["orb_seconds"] = round(time.time() - t0, 1)

    # agreement profile against ground-truth residual, the same view-based read as Fig. 4(a)
    prof = {}
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 1e9)):
        m = (dist >= lo) & (dist < hi) & (label > 0)
        if m.any():
            prof[f"{lo}-{hi if hi < 1e8 else '+'}"] = {
                "n": int(m.sum()),
                "median_agreement": round(float(np.median(agree[m])), 4),
            }
    out["profile"] = prof
    return out


def _pn(keep: np.ndarray, label: np.ndarray) -> dict:
    n = int(keep.sum())
    tp = int((keep & (label > 0)).sum())
    total = int(label.sum())
    return {
        "accepted": n,
        "true": tp,
        "precision": round(tp / n, 4) if n else 0.0,
        "recall": round(tp / total, 4) if total else 0.0,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", default=DEFAULT_ROOT)
    ap.add_argument("--emb-cache", default=EMB_CACHE)
    ap.add_argument("--patch-cache", default=PATCH_CACHE)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--retrievers", nargs="+", default=["dinov2s", "cosplace"])
    ap.add_argument("--no-orb", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args(argv)

    results = {}
    for seq in sequences.SEQUENCES:
        seq_dir = os.path.join(args.data_root, seq)
        short = sequences.short_name(seq)
        patch_p = os.path.join(args.patch_cache, f"patch_{seq}_s{args.stride}.npy")
        if not (os.path.isdir(seq_dir) and os.path.exists(patch_p)):
            print(f"skip {short} (no patch cache)", flush=True)
            continue
        gt = seqio.load_ground_truth(seq_dir)
        frames = list_frames(seq_dir, args.stride)
        idx = np.arange(0, len(gt), args.stride)[: len(frames)]
        gt_s = gt[idx]
        patches = np.load(patch_p)
        pose = seqio.load_fusion_pose(seq_dir)
        yaw = heading_from_traj(pose[:: args.stride][: len(frames)]) if pose is not None else None
        block = {"n_frames": len(frames), "retrievers": {}}
        for ret in args.retrievers:
            emb_p = os.path.join(args.emb_cache, f"emb_{seq}_{args.stride}_{ret}.npy")
            if not os.path.exists(emb_p):
                print(f"  {short}/{ret}: no embeddings, skipped", flush=True)
                continue
            emb = np.load(emb_p)
            rows, nq, npos, hit = build_population(emb, gt_s, yaw, topk=args.topk)
            print(
                f"  {short}/{ret}: {nq} queries ({npos} with a positive), "
                f"shortlist recall@10 {hit / max(npos, 1):.1%}, "
                f"{len(rows)} pairs, {int(rows[:, 2].sum())} true",
                flush=True,
            )
            sc = score_population(rows, patches, frames, use_orb=not args.no_orb)
            sc["n_queries"] = nq
            sc["n_queries_with_positive"] = npos
            sc["shortlist_recall"] = round(hit / max(npos, 1), 4)
            block["retrievers"][ret] = sc
        results[short] = block

    out_dir = Path(args.out)
    (out_dir / "results_gate_transfer.json").write_text(
        json.dumps({"config": vars(args), "sequences": results}, indent=1)
    )
    write_markdown(results, out_dir / "GATE_TRANSFER.md")
    print("wrote results_gate_transfer.json and GATE_TRANSFER.md", flush=True)
    return 0


def write_markdown(results: dict, path: Path) -> None:
    retrievers = []
    for block in results.values():
        for ret in block["retrievers"]:
            if ret not in retrievers:
                retrievers.append(ret)
    lines = [f"# Gate transfer: same verifier on {len(retrievers)} candidate populations\n"]
    lines.append(
        "Top-10 shortlist per query from "
        + ", ".join(retrievers)
        + ", same frames, same 50 m / 10 m protocol. AP is within-sequence, so it is "
        "read per row; the sequence means cover the sequences with true edges.\n"
    )
    lines.append("| sequence | retriever | queries | shortlist R@10 | AP cos | AP patch | AP cascade |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for seq, block in results.items():
        for ret, sc in block["retrievers"].items():
            lines.append(
                f"| {seq} | {ret} | {sc['n_queries']} | {sc['shortlist_recall']:.1%} | "
                f"{sc['ap_cosine']:.3f} | {sc['ap_patch']:.3f} | {sc['ap_cascade']:.3f} |"
            )
    lines.append("\n## Operating points\n")
    for seq, block in results.items():
        for ret, sc in block["retrievers"].items():
            lines.append(f"\n### {seq} / {ret} ({sc['n_pairs']} pairs, {sc['n_true']} true)\n")
            lines.append("| gate | accepted | true | precision | recall |")
            lines.append("|---|---:|---:|---:|---:|")
            for k, v in sc["gate"].items():
                lines.append(f"| {k} | {v['accepted']} | {v['true']} | {v['precision']:.1%} | {v['recall']:.1%} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
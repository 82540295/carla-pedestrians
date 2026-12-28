"""The front-end transfer table, rebuilt on the moving-frame population.

The published transfer table was assembled on the index-sampled draw, with a <10 m definition
of a true edge, so its precision column cannot be read against the gate table. This rebuilds
it under the same sampler as the gate table: candidates drawn only from moving frames, true
edges at <5 m with the 5-20 m band excluded, top-10 shortlist per query under the same 50 m
arc and 60 deg heading constraints, and identical scoring for every retriever.

    python experiments/vpr_external/transfer_moving.py [Town07 Town05 KITTI07]

Writes results_transfer_moving.json next to this file.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "experiments" / "patch_verify"))

from descriptors import LocalCosPlace  # noqa: E402

ROOT = REPO.parent / "data" / "frames" / "NLM_Repro_Assets_20261128" / "datasets"
CACHE = REPO / "cache"
COSPLACE_REPO = "D:/bilm_tip/third_party/cosplace/CosPlace-main"
COSPLACE_W = "D:/NLM_2026/weights/cosplace_ResNet50_512.pth"
EIGEN_W = "D:/NLM_2026/weights/eigenplaces_ResNet50_2048.pth"
MODEL = "D:/NLM_2026/dinov2-small"

STRIDE, ARC_MIN, TOPK, YAW_MAX = 5, 50.0, 10, 60.0
NEAR, FAR = 5.0, 20.0
ACTIVE_W, ACTIVE_M = 25, 1.0
PATCH_SHARE = 0.9


def seq_dir(name: str) -> Path:
    d = ROOT / f"{name}Data_IMU_Fusion"
    return d if d.exists() else ROOT / name


def frames_of(d: Path):
    sub = d / "image_0"
    pats = sorted((sub if sub.exists() else d).glob("*.png"))
    return [p for p in pats if p.stem.replace("_", "").isdigit()]


def gt_of(d: Path):
    g = np.genfromtxt(d / "ground_truth.txt", delimiter=",", names=True)
    return np.stack([g["pos_x"], g["pos_y"], g["pos_z"]], 1), g["yaw"].astype(float)


def moving_mask(xyz: np.ndarray) -> np.ndarray:
    n = len(xyz)
    hi = np.minimum(np.arange(n) + ACTIVE_W, n - 1)
    lo = np.maximum(np.arange(n) - ACTIVE_W, 0)
    return np.linalg.norm(xyz[hi] - xyz[lo], axis=1) >= ACTIVE_M


def dinov2_pooled(patches: np.ndarray) -> np.ndarray:
    v = patches.astype(np.float32).mean(axis=1)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)


def cosplace_emb(name: str, paths: list, weights: str = COSPLACE_W, dim: int = 512,
                 tag: str = "cosplace") -> np.ndarray:
    cache = CACHE / f"{tag}_{name}_s{STRIDE}.npy"
    if cache.exists():
        e = np.load(cache)
        if len(e) == len(paths):
            return e
    model = LocalCosPlace(COSPLACE_REPO, weights, fc_dim=dim)
    emb = []
    for k in range(0, len(paths), 8):
        out = model.encode([str(p) for p in paths[k : k + 8]])
        if isinstance(out, tuple):
            out = out[0]
        emb.append(np.asarray(out, dtype=np.float32))
        print(f"    {tag} {name} {k + 8}/{len(paths)}", flush=True)
    e = np.concatenate(emb, 0).astype(np.float32)
    np.save(cache, e)
    return e


def patch_tokens(name: str, raw_idx: np.ndarray, paths: list):
    """Patch tokens for the strided frames, aligned to the rows of the cache.

    Returns (patches, valid) where ``valid`` masks strided positions the cache does not cover,
    so callers can trim frames, poses and the moving mask to the same length.
    """
    full = CACHE / ("town07_patches.npy" if name == "Town07" else f"patch_{name}.npy")
    if full.exists():
        arr = np.load(full, mmap_mode="r")
        if arr.shape[0] == 5000:                      # keyed by raw frame index
            return arr[raw_idx], np.ones(len(raw_idx), bool)
        if arr.shape[0] == len(raw_idx):              # keyed by position in the stride
            return arr, np.ones(len(raw_idx), bool)
        rows = raw_idx // STRIDE
        valid = rows < arr.shape[0]
        return arr[rows[valid]], valid
    from run_patch_verify import encode
    cache = CACHE / f"patchmove_{name}.npy"
    if cache.exists():
        return np.load(cache, mmap_mode="r"), np.ones(len(raw_idx), bool)
    print(f"    encoding patch tokens for {name}: {len(paths)} frames", flush=True)
    _, p = encode([str(x) for x in paths], MODEL, batch=16)
    np.save(cache, p)
    return np.load(cache, mmap_mode="r"), np.ones(len(raw_idx), bool)


def population(emb: np.ndarray, xyz: np.ndarray, yaw: np.ndarray, act: np.ndarray):
    n = len(emb)
    S = emb @ emb.T
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))])
    ok = np.abs(arc[:, None] - arc[None, :]) >= ARC_MIN
    dpsi = np.abs((np.degrees(yaw[:, None] - yaw[None, :]) + 180.0) % 360.0 - 180.0)
    ok &= dpsi <= YAW_MAX
    ok &= act[:, None] & act[None, :]
    np.fill_diagonal(ok, False)
    dist = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
    rows, hit, nq, npos = [], 0, 0, 0
    for i in range(n):
        if not act[i]:
            continue
        cand = np.flatnonzero(ok[i])
        if cand.size == 0:
            continue
        nq += 1
        pos = (dist[i, cand] < NEAR) & (dist[i, cand] >= 0)
        has_pos = bool(pos.any())
        npos += int(has_pos)
        top = cand[np.argsort(-S[i, cand])[:TOPK]]
        if has_pos and (dist[i, top] < NEAR).any():
            hit += 1
        for j in top:
            d = float(dist[i, j])
            rows.append((float(S[i, j]), d, 1 if d < NEAR else (0 if d > FAR else -1), i, int(j)))
    return np.array(rows, dtype=np.float64), nq, npos, hit


def agreement(patches, i: int, j: int) -> float:
    a = np.asarray(patches[i], dtype=np.float32)
    b = np.asarray(patches[j], dtype=np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-8
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-8
    return float(((a * b).sum(1) > PATCH_SHARE).mean())


def ap(score: np.ndarray, label: np.ndarray) -> float:
    order = np.argsort(-score, kind="stable")
    y = label[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def pr(keep: np.ndarray, label: np.ndarray) -> str:
    n, tp, tot = int(keep.sum()), int((keep & (label == 1)).sum()), int((label == 1).sum())
    return f"{100 * tp / max(n, 1):.1f} / {100 * tp / max(tot, 1):.1f}"


def run(name: str, want_eigen: bool) -> dict:
    d = seq_dir(name)
    frames = frames_of(d)
    xyz, yaw = gt_of(d)
    n = min(len(frames), len(xyz))
    raw_idx = np.arange(0, n, STRIDE)
    frames = [frames[k] for k in raw_idx]
    xyz, yaw = xyz[raw_idx], yaw[raw_idx]
    act = moving_mask(gt_of(d)[0][:n])[raw_idx]
    print(f"{name}: {len(frames)} strided frames, {int(act.sum())} moving", flush=True)

    patches, valid = patch_tokens(name, raw_idx, frames)
    if not valid.all():
        print(f"  patch cache covers {int(valid.sum())} of {len(valid)} strided frames", flush=True)
        frames = [f for f, v in zip(frames, valid) if v]
        xyz, yaw, act = xyz[valid], yaw[valid], act[valid]
    retr = {"dinov2s": dinov2_pooled(np.asarray(patches))}
    retr["cosplace"] = cosplace_emb(name, frames)
    if Path(EIGEN_W).exists():
        retr["eigenplaces"] = cosplace_emb(name, frames, weights=EIGEN_W, dim=2048, tag="eigen")
    out = {"frames": len(frames), "moving": int(act.sum()), "retrievers": {}}

    for ret, emb in retr.items():
        rows, nq, npos, hit = population(emb, xyz, yaw, act)
        keep = rows[:, 2] >= 0
        rows = rows[keep]
        score, dist, label = rows[:, 0], rows[:, 1], rows[:, 2]
        agr = np.array([agreement(patches, int(r[3]), int(r[4])) for r in rows])
        out["retrievers"][ret] = {
            "queries": nq,
            "queries_with_positive": npos,
            "recall_at_10": round(hit / max(npos, 1), 4),
            "pairs": int(len(rows)),
            "true": int(label.sum()),
            "ap_cos": round(ap(score, label), 4),
            "ap_agr": round(ap(agr, label), 4),
            "cos094": pr(score >= 0.94, label),
            "cos090_agr020": pr((score >= 0.90) & (agr >= 0.20), label),
        }
        r = out["retrievers"][ret]
        print(f"  {name}/{ret}: {r['pairs']} pairs {r['true']} true | R@10 {100 * r['recall_at_10']:.1f} "
              f"AP {r['ap_cos']:.3f}/{r['ap_agr']:.3f} | 0.94 {r['cos094']} | 0.90+a {r['cos090_agr020']}",
              flush=True)
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or ["Town07"]
    res = {}
    for nm in names:
        res[nm] = run(nm, want_eigen=False)
    (HERE / "results_transfer_moving.json").write_text(json.dumps(res, indent=1))
    print("wrote results_transfer_moving.json")
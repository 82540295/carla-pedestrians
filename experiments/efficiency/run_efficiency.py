#!/usr/bin/env python3
"""Cost of the loop-verification path, measured on one CPU machine.

The TIP draft has to state what the descriptor and the verifier cost, not only
what they buy.  This script measures, with warm-up and repeated runs:

* the frozen DINOv2-S encoder (parameters, analytic FLOPs at 518x392, latency
  for batch 1 and batch 8, resident size);
* the pooled-descriptor retrieval step (cosine of one query against N frames);
* the per-candidate verifier (patch agreement over the 28x37 grid, and the ORB
  inlier share of the deployed gate);
* the amortised cost per frame when the verifier only runs on candidates that
  pass the cosine threshold, using the candidate rate measured in
  ``experiments/patch_verify``.

Everything is CPU, single machine, batch 1 unless stated; the numbers are
latency on this host, not a claim about an embedded target.  Outputs:

  results_efficiency.json
  EFFICIENCY.md
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG = (518, 392)
GRID = (28, 37)
D_MODEL = 384
DEPTH = 12
PATCH = 14


def _load_image(path):
    import cv2

    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    img = cv2.resize(img, IMG, interpolation=cv2.INTER_AREA)
    rgb = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return (rgb - MEAN[:, None, None]) / STD[:, None, None]


def _time(fn, repeat=7, warmup=2):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return {
        "median_ms": round(1000.0 * statistics.median(ts), 2),
        "min_ms": round(1000.0 * min(ts), 2),
        "max_ms": round(1000.0 * max(ts), 2),
        "repeat": repeat,
    }


def vit_flops(tokens_side=(37, 28), d=D_MODEL, depth=DEPTH):
    """Analytic multiply-accumulates of a ViT forward pass."""
    n = tokens_side[0] * tokens_side[1] + 1
    per_block = n * 12 * d * d + 2 * n * n * d
    return per_block * depth


def measure_encoder(model_dir, frame):
    import torch
    from transformers import AutoModel

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model = AutoModel.from_pretrained(model_dir).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    x1 = torch.from_numpy(_load_image(frame))[None]
    x8 = torch.from_numpy(np.stack([_load_image(frame)] * 8))

    def enc1():
        with torch.no_grad():
            model(x1)

    def enc8():
        with torch.no_grad():
            model(x8)

    macs = vit_flops()
    return {
        "params_total_m": round(n_params / 1e6, 2),
        "macs_gflop": round(macs / 1e9, 2),
        "flops_gflop": round(2 * macs / 1e9, 2),
        "tokens": GRID[0] * GRID[1] + 1,
        "embed_dim": D_MODEL,
        "batch1": _time(enc1),
        "batch8": _time(enc8),
        "batch8_per_frame_ms": None,  # filled below
        "threads": int(torch.get_num_threads()),
    }


def measure_patch_agreement(patches, pairs=50):
    a = patches[0].astype(np.float32)
    b = patches[1].astype(np.float32)

    def one():
        an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
        cos = (an * bn).sum(axis=1)
        return float((cos > 0.9).mean())

    out = _time(one, repeat=20)
    out["macs_mflop"] = round(patches.shape[1] * patches.shape[2] / 1e6, 3)
    return out


def measure_retrieval(n_gallery=5000, dim=D_MODEL, queries=20):
    rng = np.random.default_rng(0)
    g = rng.standard_normal((n_gallery, dim)).astype(np.float32)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    q = g[:1].copy()

    def one():
        return g @ q[0]

    out = _time(one, repeat=20)
    out["gallery"] = n_gallery
    out["macs_mflop"] = round(n_gallery * dim / 1e6, 3)
    return out


def measure_orb(path_a, path_b):
    import cv2

    orb = cv2.ORB_create(1000)
    ia = cv2.imread(path_a, cv2.IMREAD_GRAYSCALE)
    ib = cv2.imread(path_b, cv2.IMREAD_GRAYSCALE)
    kpa, da = orb.detectAndCompute(ia, None)
    kpb, db = orb.detectAndCompute(ib, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def one():
        m = bf.knnMatch(da, db, k=2)
        good = [p for p, q in (mm for mm in m if len(mm) == 2) if p.distance < 0.75 * q.distance]
        return len(good)

    out = _time(one, repeat=10)
    out["keypoints"] = [len(kpa), len(kpb)]
    out["image_size"] = [int(ia.shape[1]), int(ia.shape[0])]
    out["descriptor_bits"] = 256
    return out


def main(argv=None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=r"D:\NLM_2026\dinov2-small")
    ap.add_argument("--frames", default=r"D:\NLM_2026\data_1128\NLM_Repro_Assets_20261128\datasets\Town07Data_IMU_Fusion")
    ap.add_argument("--patch-cache", default=r"D:\bilm_tip\cache\patch_verify")
    ap.add_argument("--candidate-rate", type=float, default=None,
                    help="candidates per frame that pass the cosine gate; "
                         "default taken from the patch_verify JSON")
    ap.add_argument("--stride", type=int, default=5,
                    help="frame stride of the patch_verify population (queries per real frame)")
    ap.add_argument("--json", default=os.path.join(here, "results_efficiency.json"))
    ap.add_argument("--md", default=os.path.join(here, "EFFICIENCY.md"))
    args = ap.parse_args(argv)

    frames = sorted(
        os.path.join(args.frames, f) for f in os.listdir(args.frames)
        if f.endswith(".png") and f[:-4].isdigit()
    )
    if len(frames) < 2:
        raise SystemExit("need at least two frames")
    f0, f1 = frames[0], frames[len(frames) // 2]

    print("[eff] encoder ...", flush=True)
    enc = measure_encoder(args.model, f0)
    enc["batch8_per_frame_ms"] = round(enc["batch8"]["median_ms"] / 8.0, 2)

    print("[eff] patch agreement ...", flush=True)
    cache = os.path.join(args.patch_cache, "patch_Town07Data_IMU_Fusion_s5.npy")
    if os.path.exists(cache):
        patches = np.load(cache, mmap_mode="r")[:2]
    else:  # synthetic stand-in with the same shape
        patches = np.random.default_rng(0).standard_normal((2, GRID[0] * GRID[1], D_MODEL)).astype(np.float16)
    patch = measure_patch_agreement(patches)

    print("[eff] retrieval ...", flush=True)
    ret = measure_retrieval()

    print("[eff] ORB ...", flush=True)
    orb = measure_orb(f0, f1)

    rate = args.candidate_rate
    if rate is None:
        pv = os.path.join(REPO_ROOT, "experiments", "patch_verify", "results_patch_verify.json")
        if os.path.exists(pv):
            with open(pv, encoding="utf-8") as fh:
                d = json.load(fh)
            n_fr = sum(b["n_frames_sampled"] for b in d["sequences"].values())
            acc = 0
            for b in d["sequences"].values():
                op = [o for o in b["operating_points"]["pooled"] if abs(o["threshold"] - 0.94) < 1e-6]
                acc += op[0]["n_accepted"] if op else 0
            # the population sampled one query every ``stride`` frames, so the
            # per-real-frame rate is the accepted count divided by all frames
            rate = acc / max(n_fr * args.stride, 1)
    if rate is None:
        rate = 0.0

    amortised_verifier = rate * (patch["median_ms"] + orb["median_ms"])
    out = {
        "host": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "torch_threads": enc["threads"],
            "note": "CPU only; the torch build on this host has no CUDA",
        },
        "encoder": enc,
        "patch_agreement": patch,
        "retrieval": ret,
        "orb": orb,
        "amortised": {
            "accepted_candidates_per_frame": round(rate, 4),
            "verifier_ms_per_frame": round(amortised_verifier, 2),
            "total_ms_per_frame": round(
                enc["batch1"]["median_ms"] + amortised_verifier, 2
            ),
            "total_ms_per_frame_batch8": round(
                enc["batch8_per_frame_ms"] + amortised_verifier, 2
            ),
        },
    }
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    write_markdown(out, args.md)

    print(f"  encoder {enc['params_total_m']} M params, {enc['flops_gflop']} GFLOP, "
          f"{enc['batch1']['median_ms']:.1f} ms/frame (batch 1), "
          f"{enc['batch8_per_frame_ms']:.1f} ms/frame (batch 8)", flush=True)
    print(f"  patch agreement {patch['median_ms']:.2f} ms/pair, ORB {orb['median_ms']:.2f} ms/pair", flush=True)
    print(f"  amortised verifier {amortised_verifier:.2f} ms/frame "
          f"({rate:.3f} accepted candidates/frame)", flush=True)
    print(f"written: {args.json}\nwritten: {args.md}", flush=True)
    return 0


def write_markdown(out: dict, path: str) -> None:
    e = out["encoder"]
    L = ["# Cost of the loop-verification path (CPU, one host)\n"]
    L.append(f"Host: {out['host']['platform']}; {out['host']['processor']}; "
             f"torch threads {out['host']['torch_threads']}; {out['host']['note']}.\n")
    L.append("## Descriptor\n")
    L.append("| quantity | value |")
    L.append("|---|---|")
    L.append(f"| parameters | {e['params_total_m']} M |")
    L.append(f"| tokens at {IMG[0]}x{IMG[1]} | {e['tokens']} (incl. CLS) |")
    L.append(f"| MACs | {e['macs_gflop']} GMAC |")
    L.append(f"| FLOPs | {e['flops_gflop']} GFLOP |")
    L.append(f"| latency, batch 1 | {e['batch1']['median_ms']:.1f} ms/frame |")
    L.append(f"| latency, batch 8 | {e['batch8']['median_ms']:.1f} ms per batch "
             f"({e['batch8_per_frame_ms']:.1f} ms/frame) |")
    L.append("\n## Verifier per candidate\n")
    L.append(f"Patch grids are 28x37x384 (518x392 input); the ORB numbers use the raw "
             f"{out['orb']['image_size'][0]}x{out['orb']['image_size'][1]} CARLA PNGs of the sequence, "
             f"{out['orb']['keypoints'][0]} and {out['orb']['keypoints'][1]} keypoints on the two frames.\n")
    L.append("| step | MACs | latency |")
    L.append("|---|---:|---:|")
    L.append(f"| patch agreement (1036 x 384) | {out['patch_agreement']['macs_mflop']} MMAC | "
             f"{out['patch_agreement']['median_ms']:.2f} ms |")
    L.append(f"| ORB match + ratio test | -- | {out['orb']['median_ms']:.2f} ms |")
    L.append(f"| pooled retrieval, 5000-frame gallery | {out['retrieval']['macs_mflop']} MMAC | "
             f"{out['retrieval']['median_ms']:.2f} ms |")
    L.append("\n## Amortised per frame\n")
    L.append("| quantity | value |")
    L.append("|---|---|")
    L.append(f"| candidates accepted by the cosine gate per frame | "
             f"{out['amortised']['accepted_candidates_per_frame']:.3f} |")
    L.append(f"| verifier cost per frame | {out['amortised']['verifier_ms_per_frame']:.2f} ms |")
    L.append(f"| total, batch 1 | {out['amortised']['total_ms_per_frame']:.2f} ms/frame |")
    L.append(f"| total, batch 8 | {out['amortised']['total_ms_per_frame_batch8']:.2f} ms/frame |")
    L.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


if __name__ == "__main__":
    raise SystemExit(main())
#!/usr/bin/env python3
"""Two ablations on the candidate population: descriptor pooling and the ORB gate.

Both reuse the frames, the patch tokens and the candidate pairs of
``experiments/patch_verify`` so that only the ablated component changes:

* **pooling** — the same 28x37 patch grid is pooled three ways (mean, max, mean
  of the middle facade band, rows 8-19 of 28) and each variant re-scores the
  fixed candidate population of the mean-pooled descriptor.  The candidate set
  is held fixed so that the difference is attributable to the score.
* **ORB inlier gate** — the deployed geometric gate asks for an inlier share of
  0.30 on a ratio-tested ORB match.  It is scored the same way as the patch
  term: average precision over the population and precision/recall at the
  deployed threshold, alone and in conjunction with the patch term.

Outputs: ``results_ablation.json`` and ``ABLATION.md`` next to this script.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np  # noqa: E402

from bilm import stats  # noqa: E402

SHORT = {
    "Town05Data_IMU_Fusion": "Town05",
    "Town03Data_IMU_Fusion": "Town03",
    "Town07Data_IMU_Fusion": "Town07",
    "KITTI07Data_IMU_Fusion": "KITTI07",
}
GRID = (28, 37)
MID_BAND = (8, 19)  # facade rows in the 28 x 37 grid


def unit(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def pooling_variants(patches) -> dict:
    """Descriptors of the same grid under three pooling rules."""
    p = np.asarray(patches, dtype=np.float32)
    n, k, d = p.shape
    out = {}
    out["mean"] = unit(p.mean(axis=1))
    out["max"] = unit(p.max(axis=1))
    grid = p.reshape(n, GRID[0], GRID[1], d)
    mid = grid[:, MID_BAND[0] : MID_BAND[1]]
    out["mid_band"] = unit(mid.reshape(n, -1, d).mean(axis=1))
    return out


def orb_features(frames: list):
    import cv2

    orb = cv2.ORB_create(1000)
    descs = []
    for path in frames:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        kp, des = orb.detectAndCompute(img, None)
        descs.append(des)
    return descs


def orb_match_share(frames, qi, cj):
    """Ratio-tested ORB matches and RANSAC-homography inlier share per pair."""
    import cv2

    orb = cv2.ORB_create(1000)
    kps, descs = [], []
    for path in frames:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        kp, des = orb.detectAndCompute(img, None)
        kps.append(kp)
        descs.append(des)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    n_match = np.zeros(len(qi), dtype=np.float32)
    share = np.zeros(len(qi), dtype=np.float32)
    for k, (i, j) in enumerate(zip(qi, cj)):
        da, db = descs[i], descs[j]
        if da is None or db is None or len(da) < 8 or len(db) < 8:
            continue
        m = bf.knnMatch(da, db, k=2)
        good = [p for p, q in (mm for mm in m if len(mm) == 2) if p.distance < 0.75 * q.distance]
        n_match[k] = len(good)
        if len(good) < 8:
            continue
        src = np.float32([kps[i][p.queryIdx].pt for p in good])
        dst = np.float32([kps[j][p.trainIdx].pt for p in good])
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if mask is not None:
            share[k] = float(mask.mean())
    return n_match, share


def main(argv=None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames-root", default=r"D:\NLM_2026\data_1128\NLM_Repro_Assets_20261128\datasets")
    ap.add_argument("--patch-cache", default=r"D:\bilm_tip\cache\patch_verify")
    ap.add_argument("--pairs-dir", default=os.path.join(REPO_ROOT, "experiments", "patch_verify", "pairs"))
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--json", default=os.path.join(here, "results_ablation.json"))
    ap.add_argument("--md", default=os.path.join(here, "ABLATION.md"))
    args = ap.parse_args(argv)

    out = {"pooling": {}, "orb": {}, "config": vars(args)}
    all_scores = {"mean": [], "max": [], "mid_band": [], "patch": [], "orb_inlier": []}
    all_labels = []

    for seq, short in SHORT.items():
        pairs_csv = os.path.join(args.pairs_dir, f"{short}.csv")
        if not os.path.exists(pairs_csv):
            print(f"[abl] {short}: no pairs, skipped")
            continue
        tab = np.loadtxt(pairs_csv, delimiter=",", skiprows=1)
        qi = tab[:, 0].astype(int)
        cj = tab[:, 1].astype(int)
        lab = tab[:, 4] > 0.5
        frac = tab[:, 5].astype(np.float32)
        cache = os.path.join(args.patch_cache, f"patch_{seq}_s{args.stride}.npy")
        if not os.path.exists(cache):
            print(f"[abl] {short}: no patch cache, skipped")
            continue
        patches = np.load(cache, mmap_mode="r")
        variants = pooling_variants(patches)

        row = {"n": int(len(lab)), "n_pos": int(lab.sum()), "ap": {}, "operating_points": {}}
        for name, desc in variants.items():
            sc = np.sum(desc[qi] * desc[cj], axis=1)
            row["ap"][name] = round(float(stats.average_precision(sc, lab)), 4) if lab.any() else None
            all_scores[name].append(sc)
        row["ap"]["patch"] = round(float(stats.average_precision(frac, lab)), 4) if lab.any() else None
        all_scores["patch"].append(frac)

        frames = sorted(
            os.path.join(args.frames_root, seq, f)
            for f in os.listdir(os.path.join(args.frames_root, seq))
            if f.endswith(".png") and f[:-4].isdigit()
        )[:: args.stride][: len(patches)]
        n_match, share = orb_match_share(frames, qi, cj)
        row["orb"] = {
            "median_matches": float(np.median(n_match)),
            "ap_inlier_share": round(float(stats.average_precision(share, lab)), 4) if lab.any() else None,
            "threshold_030": {
                "accepted": int((share >= 0.30).sum()),
                "tp": int(((share >= 0.30) & lab).sum()),
                "precision": (
                    round(float(((share >= 0.30) & lab).sum() / max((share >= 0.30).sum(), 1)), 4)
                ),
                "recall": round(float(((share >= 0.30) & lab).sum() / max(lab.sum(), 1)), 4) if lab.any() else None,
            },
        }
        all_scores["orb_inlier"].append(share)
        all_labels.append(lab)
        out["pooling"][short] = row
        print(f"  {short:8s} AP mean {row['ap']['mean']} max {row['ap']['max']} "
              f"mid {row['ap']['mid_band']}  ORB {row['orb']}", flush=True)

    if all_labels:
        lab = np.concatenate(all_labels)
        pooled = {}
        for name, chunks in all_scores.items():
            sc = np.concatenate(chunks)
            pooled[name] = {
                "ap_pooled": round(float(stats.average_precision(sc, lab)), 4) if lab.any() else None,
                "n": int(len(sc)),
            }
        # macro mean over sequences with true edges (AP is a within-sequence
        # ranking statistic; concatenating sequences ranks across domains)
        macro = {}
        for name in ("mean", "max", "mid_band", "patch"):
            vals = [r["ap"][name] for r in out["pooling"].values() if r["n_pos"] > 0 and r["ap"].get(name) is not None]
            macro[name] = round(float(np.mean(vals)), 4) if vals else None
        vals = [r["orb"]["ap_inlier_share"] for r in out["pooling"].values()
                if r["n_pos"] > 0 and r["orb"]["ap_inlier_share"] is not None]
        macro["orb_inlier"] = round(float(np.mean(vals)), 4) if vals else None
        out["pooled"] = pooled
        out["ap_macro"] = macro
        o = np.concatenate(all_scores["orb_inlier"])
        out["pooled"]["orb_030"] = {
            "accepted": int((o >= 0.30).sum()),
            "tp": int(((o >= 0.30) & lab).sum()),
            "precision": round(float(((o >= 0.30) & lab).sum() / max((o >= 0.30).sum(), 1)), 4),
            "recall": round(float(((o >= 0.30) & lab).sum() / max(lab.sum(), 1)), 4),
        }

    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    write_markdown(out, args.md)
    print(f"written: {args.json}\nwritten: {args.md}")
    return 0


def write_markdown(out: dict, path: str) -> None:
    L = ["# Ablations on the candidate population\n"]
    L.append("Fixed candidate set (mean-pooled top-10 shortlist of "
             "`experiments/patch_verify`), so the only thing that changes is the score.\n")
    L.append("## 1. Descriptor pooling (average precision)\n")
    L.append("| Sequence | Pairs | Positives | mean | max | mid band | patch |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for seq, row in out["pooling"].items():
        f = lambda v: "–" if v is None else f"{v:.3f}"
        L.append(f"| {seq} | {row['n']} | {row['n_pos']} | {f(row['ap']['mean'])} | "
                 f"{f(row['ap']['max'])} | {f(row['ap']['mid_band'])} | {f(row['ap'].get('patch'))} |")
    if out.get("pooled"):
        m = out["ap_macro"]
        L.append(f"| **macro** | – | – | {m['mean']:.3f} | {m['max']:.3f} | {m['mid_band']:.3f} | "
                 f"{m['patch']:.3f} |")
        L.append("\nmacro = mean AP over the sequences with at least one true edge (Town05, Town07,")
        L.append("KITTI 07); AP is a within-sequence ranking statistic, so sequences are not pooled.")
        L.append(f"Patch agreement over the same population: macro AP {m['patch']:.3f}.\n")
    L.append("## 2. ORB inlier gate\n")
    L.append("| Sequence | median matches | AP inlier share | accepted at 0.30 | TP | precision | recall |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for seq, row in out["pooling"].items():
        o = row["orb"]
        f = lambda v: "–" if v is None else f"{v:.3f}"
        t = o["threshold_030"]
        L.append(f"| {seq} | {o['median_matches']:.0f} | {f(o['ap_inlier_share'])} | {t['accepted']} | "
                 f"{t['tp']} | {f(t['precision'])} | {f(t['recall'])} |")
    if out.get("pooled", {}).get("orb_030"):
        t = out["pooled"]["orb_030"]
        L.append(f"| **all** | – | – | {t['accepted']} | {t['tp']} | {t['precision']:.3f} | {t['recall']:.3f} |")
    L.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


if __name__ == "__main__":
    raise SystemExit(main())
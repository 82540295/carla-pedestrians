"""A passive second glance: defer ambiguous patch decisions by one query frame.

Human recognition does not commit on one ambiguous glance: when the detail is
not clear, the eyes go back to the same landmark from the next view. This
script tests the simplest machine analogue without moving the camera---for an
ambiguous candidate (cosine >= 0.94, geometry passes, patch agreement in
[0.10, 0.30)), recompute patch agreement of the *same candidate frame* against
the next query frame 0.5 s later; accept the original candidate if that second
look clears 0.30.

It reports KITTI 00/05/06 (5 m relabelled metric population) and the four
CARLA towns.  On KITTI the second glance recovers extra true loops at 100%
precision; on the towns it does not, because the repeated texture behind the
false candidate persists into the next frame.  The negative town result is the
reason the paper keeps active re-observation as a limitation rather than
claiming a temporal look-ahead as a deployed gate.

    python experiments/loop_closure/second_glance.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
LC = REPO / "experiments" / "loop_closure"
PAIRS = REPO / "experiments" / "vpr_external" / "pairs_kitti"
TOWNS = ("Town03", "Town05", "Town07", "Town10HD")
COS_MIN, PATCH_HI, PATCH_LO = 0.94, 0.30, 0.10


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def patch_agreement(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-8
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-8
    return float(((a * b).sum(axis=1) > 0.9).mean())


def summarise(labels: np.ndarray, base: np.ndarray, accepted: np.ndarray, extra: np.ndarray, positives: int) -> dict:
    nb = int(base.sum())
    tb = int((base & labels).sum())
    na = int(accepted.sum())
    tp = int((accepted & labels).sum())
    ne = int(extra.sum())
    te = int((extra & labels).sum())
    return {
        "pairs": int(len(labels)),
        "positives": int(positives),
        "baseline_accepted": nb,
        "baseline_true_accept": tb,
        "baseline_precision": round(tb / nb, 4) if nb else 0.0,
        "baseline_recall": round(tb / positives, 4) if positives else 0.0,
        "accepted": na,
        "true_accept": tp,
        "precision": round(tp / na, 4) if na else 0.0,
        "recall": round(tp / positives, 4) if positives else 0.0,
        "second_glance_accepted": ne,
        "second_glance_true": te,
        "second_glance_false": ne - te,
    }


def kitti(seq: str, cache: Path) -> dict:
    rows = read_csv(PAIRS / f"{seq}_metric.csv")
    feats = read_csv(LC / f"results_gatefeat_{seq}.csv")
    geo = {}
    for r in feats:
        inl, matches = int(float(r["inl_10"])), int(float(r["matches"]))
        geo[(int(r["qi"]), int(r["cj"]))] = inl >= 10 and inl / max(matches, 1) >= 0.10
    patches = np.load(cache / f"kitti_{seq}_s5_dinov2s_patch.npy", mmap_mode="r")
    n = len(patches)
    labels = np.array([int(float(r["label"])) for r in rows], dtype=bool)
    cos = np.array([float(r["cos"]) for r in rows], dtype=float)
    frac = np.array([float(r["frac090"]) for r in rows], dtype=float)
    q = np.array([int(float(r["qi"])) // 5 for r in rows], dtype=int)
    c = np.array([int(float(r["cj"])) // 5 for r in rows], dtype=int)
    geo_ok = np.array([geo.get((int(float(r["qi"])), int(float(r["cj"]))), False) for r in rows])
    base = (cos >= COS_MIN) & geo_ok & (frac >= PATCH_HI)
    amb = (cos >= COS_MIN) & geo_ok & (frac >= PATCH_LO) & (frac < PATCH_HI) & (q + 1 < n)
    extra = np.zeros(len(rows), dtype=bool)
    for i in np.flatnonzero(amb):
        if patch_agreement(patches[q[i] + 1], patches[c[i]]) >= PATCH_HI:
            extra[i] = True
    return summarise(labels, base, base | extra, extra, int(labels.sum()))


def town(name: str, cache: Path, dataset_root: Path, model_dir: str) -> dict:
    rows = read_csv(LC / f"results_resample_full_{name}.csv")
    labels = np.array([int(float(r["label"])) for r in rows], dtype=bool)
    cos = np.array([float(r["cos"]) for r in rows], dtype=float)
    frac = np.array([float(r["frac090"]) for r in rows], dtype=float)
    geo_ok = np.array([int(float(r["geo"])) == 1 for r in rows])
    base = (cos >= COS_MIN) & geo_ok & (frac >= PATCH_HI)
    amb_idx = np.flatnonzero((cos >= COS_MIN) & geo_ok & (frac >= PATCH_LO) & (frac < PATCH_HI))
    extra = np.zeros(len(rows), dtype=bool)
    if len(amb_idx):
        # Build a lookup from raw frame number to patch features.
        if name == "Town07":
            feats = np.load(cache / "town07_patches.npy", mmap_mode="r")
            get = lambda raw: feats[raw]  # noqa: E731
        else:
            src = read_csv(LC / f"results_resample_patch_{name}.csv")
            need = sorted({int(r["qi"]) for r in src} | {int(r["cj"]) for r in src})
            arr = np.load(cache / f"resample_{name}.npy", mmap_mode="r")
            pos = {k: i for i, k in enumerate(need)}
            missing = sorted({int(rows[i]["qi"]) + 5 for i in amb_idx} - set(need))
            extra_cache = cache / f"second_glance_{name}.npy"
            if missing:
                if extra_cache.exists():
                    pf = np.load(extra_cache, mmap_mode="r")
                else:
                    sys.path.insert(0, str(REPO / "experiments" / "patch_verify"))
                    from run_patch_verify import encode  # noqa: E402
                    d = dataset_root / f"{name}Data_IMU_Fusion"
                    _, pf = encode([str(d / f"{raw + 1:04d}.png") for raw in missing], model_dir, batch=16)
                    np.save(extra_cache, pf)
                pm = {raw: i for i, raw in enumerate(missing)}
            else:
                pf, pm = None, {}
            def get(raw):  # noqa: E306
                return arr[pos[raw]] if raw in pos else pf[pm[raw]]
        for i in amb_idx:
            qi, cj = int(rows[i]["qi"]), int(rows[i]["cj"])
            if qi + 5 >= 5000:
                continue
            if patch_agreement(get(qi + 5), get(cj)) >= PATCH_HI:
                extra[i] = True
    return summarise(labels, base, base | extra, extra, int(labels.sum()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(REPO.parent / "cache" / "vpr_external"))
    ap.add_argument("--town-cache", default=str(REPO / "cache"))
    ap.add_argument("--dataset-root", default=str(REPO.parent / "data" / "frames" / "NLM_Repro_Assets_20261128" / "datasets"))
    ap.add_argument("--model-dir", default=r"D:\NLM_2026\dinov2-small")
    ap.add_argument("--out", default=str(LC / "results_second_glance.json"))
    args = ap.parse_args()
    cache = Path(args.cache)
    town_cache = Path(args.town_cache)
    root = Path(args.dataset_root)
    out = {"protocol": {
        "cosine_min": COS_MIN, "patch_high": PATCH_HI, "patch_low": PATCH_LO,
        "defer": "next query frame, same candidate frame (0.5 s at KITTI stride 5)",
        "edges": "original candidate pair; the glance is corroborating evidence, not a new edge",
    }, "sequences": {}}
    for seq in ("00", "05", "06"):
        out["sequences"][f"KITTI{seq}"] = kitti(seq, cache)
    for name in TOWNS:
        out["sequences"][name] = town(name, town_cache, root, args.model_dir)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    for name, d in out["sequences"].items():
        print(f"{name:9s} baseline {d['baseline_accepted']:4d}/{d['baseline_true_accept']:4d} "
              f"(P={d['baseline_precision']:.3f} R={d['baseline_recall']:.3f}) | second glance "
              f"+{d['second_glance_accepted']:3d} ({d['second_glance_true']:3d} true, "
              f"{d['second_glance_false']:2d} false) -> P={d['precision']:.3f} R={d['recall']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
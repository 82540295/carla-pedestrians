"""Descriptor-agnostic check of the verifier on the Nordland window.

The gate in the manuscript is thresholded at a cosine value that was calibrated
on the DINOv2-S score distribution.  That threshold does not transfer to another
front end, so comparing operating points across descriptors is meaningless.  The
question that *is* comparable is ranking: given the shortlist a front end
proposes, does the patch agreement order the rows better than the front end's own
cosine?  This script answers that with average precision, which needs no
threshold.

Usage:
    python experiments/vpr_external/gate_on_frontends.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bilm import vpr  # noqa: E402
from bilm.gates import patch_agreement  # noqa: E402

CACHE = Path("D:/bilm_tip/cache/vpr_external")
NORD = Path("D:/bilm_tip/data/nordland")
TOL = 2
TOPK = 10


def _place(p: Path) -> int:
    return int("".join(ch for ch in p.stem if ch.isdigit()))


def _ap(score: np.ndarray, positive: np.ndarray) -> float:
    order = np.argsort(-score)
    hit = positive[order]
    if not hit.any():
        return 0.0
    precision = np.cumsum(hit) / np.arange(1, len(hit) + 1)
    return float((precision * hit).sum() / hit.sum())


def main() -> int:
    gal = sorted(NORD.joinpath("spring").glob("*.png"), key=_place)
    qry = sorted(NORD.joinpath("fall").glob("*.png"), key=_place)
    gp = CACHE / f"patches_spring_{len(gal)}.npy"
    qp = CACHE / f"patches_fall_{len(qry)}.npy"
    if not (gp.exists() and qp.exists()):
        print(f"missing patch cache: {gp.name} / {qp.name}")
        return 1
    gp, qp = np.load(gp), np.load(qp)
    gplace = np.array([_place(p) for p in gal])
    qplace = np.array([_place(p) for p in qry])

    rows = {"n_queries": len(qry), "tolerance": TOL, "topk": TOPK, "frontends": {}}
    ks = (1, 2, 3, 5, 10)
    for name in ("dinov2s", "dinov2vlad", "cosplace"):
        fg, fq = CACHE / f"emb_spring_5_{name}.npy", CACHE / f"emb_fall_5_{name}.npy"
        if not (fg.exists() and fq.exists()):
            print(f"skip {name}: no cached embedding")
            continue
        S = vpr.normalize_rows(np.load(fq)) @ vpr.normalize_rows(np.load(fg)).T
        cos_all, cos_top, pat_top, pos_top = [], [], [], []
        hits = {k: 0 for k in ks}
        n_q = 0
        for i in range(S.shape[0]):
            order = np.argsort(-S[i])[:TOPK]
            lab = np.abs(int(qplace[i]) - gplace[order].astype(int)) <= TOL
            pat = np.array([patch_agreement(qp[i].astype(np.float32), gp[j].astype(np.float32))
                            for j in order])
            n_q += 1
            for k in ks:
                head = slice(0, min(k, len(lab)))
                hits[k] += int(lab[head][np.argmax(pat[head])])
            for j, p, y in zip(order, pat, lab):
                cos_all.append(float(S[i, j]))
                cos_top.append(float(S[i, j]))
                pat_top.append(p)
                pos_top.append(bool(y))
        cos_top = np.array(cos_top)
        pat_top = np.array(pat_top)
        pos_top = np.array(pos_top)
        rows["frontends"][name] = {
            "shortlist_rows": int(len(pos_top)),
            "shortlist_positives": int(pos_top.sum()),
            "cosine_range": [round(float(cos_top.min()), 3), round(float(cos_top.max()), 3)],
            "ap_cosine": round(_ap(cos_top, pos_top), 4),
            "ap_patch": round(_ap(pat_top, pos_top), 4),
            "median_agreement_true": round(float(np.median(pat_top[pos_top])), 4),
            "median_agreement_false": round(float(np.median(pat_top[~pos_top])), 4),
            "rank1_cosine": round(float(pos_top.reshape(n_q, TOPK)[:, 0].mean()), 4),
            "rank1_patch_by_k": {str(k): round(hits[k] / n_q, 4) for k in ks},
        }
        print(name, rows["frontends"][name], flush=True)

    out = Path("experiments/vpr_external/results_gate_frontends.json")
    out.write_text(json.dumps(rows, indent=1))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
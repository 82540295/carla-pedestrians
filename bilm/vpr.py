"""Sequence-level visual place recognition on released per-frame embeddings.

Three evaluation protocols, all computed from the frozen DINOv2-S embeddings
(``slam_results/pr_dinov2s.npy``) and the ground-truth trajectory:

1. :func:`revisit_retrieval` -- query frames that revisit a previously seen place
   (``pr_loop_labels.npz``, mined with R = 10 m and arc separation >= 50 m); the
   gallery is restricted to frames at least ``min_arc`` metres earlier along the
   trajectory; a hit is any top-N frame sharing the query's place id.
2. :func:`temporal_retrieval` -- every frame is a query, the gallery is again the
   past frames at least ``min_arc`` metres earlier, and a hit is any top-N frame
   within ``radius`` metres of the query (KITTI-style sequence recall).
3. :func:`event_level_pr` -- event-level loop-candidate precision / recall under
   a cosine threshold sweep. Oracle revisit events are frame pairs closer than
   5 m with arc separation > 50 m, merged with a 30-frame gap; candidates are the
   top-1 past frame per query with a 30-frame merge; a candidate matches an
   oracle event when both endpoints lie within 10 m (the KBS ``pr_eval.py``
   protocol).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

__all__ = [
    "arc_length",
    "normalize_rows",
    "cosine_matrix",
    "revisit_retrieval",
    "temporal_retrieval",
    "event_level_pr",
]

_EPS = 1e-12


def arc_length(points: np.ndarray) -> np.ndarray:
    """Cumulative arc length per frame (``arc[0] = 0``)."""
    points = np.asarray(points, dtype=float)
    if len(points) == 0:
        return np.zeros(0)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def normalize_rows(emb: np.ndarray) -> np.ndarray:
    emb = np.asarray(emb, dtype=np.float32)
    denom = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.maximum(denom, _EPS)


def cosine_matrix(emb: np.ndarray) -> np.ndarray:
    """Full ``N x N`` cosine similarity matrix of unit-normalised embeddings."""
    e = normalize_rows(emb)
    return e @ e.T


def revisit_retrieval(
    emb: np.ndarray,
    place_id: np.ndarray,
    arc: np.ndarray,
    min_arc: float = 50.0,
    topk: Sequence[int] = (1, 5, 10),
) -> Dict[str, object]:
    """Recall@N for labelled revisit frames (see module docstring, protocol 1)."""
    emb = normalize_rows(emb)
    place_id = np.asarray(place_id)
    arc = np.asarray(arc, dtype=float)
    S = emb @ emb.T
    kmax = max(topk)
    hits = {k: 0 for k in topk}
    n = 0
    for i in np.flatnonzero(place_id >= 0):
        b = int(np.searchsorted(arc, arc[i] - min_arc, side="right"))
        if b <= 0:
            continue
        positives = place_id[:b] == place_id[i]
        if not positives.any():
            continue
        n += 1
        order = np.argsort(-S[i, :b])[:kmax]
        top_pos = positives[order]
        for k in topk:
            if top_pos[:k].any():
                hits[k] += 1
    return {
        "protocol": "revisit",
        "n_queries": int(n),
        "recall": {int(k): (hits[k] / n if n else float("nan")) for k in topk},
    }


def temporal_retrieval(
    emb: np.ndarray,
    gt: np.ndarray,
    arc: np.ndarray | None = None,
    min_arc: float = 50.0,
    radius: float = 10.0,
    topk: Sequence[int] = (1, 5, 10),
) -> Dict[str, object]:
    """Recall@N for past-frame retrieval with a geometric positivity radius."""
    emb = normalize_rows(emb)
    gt = np.asarray(gt, dtype=float)
    if arc is None:
        arc = arc_length(gt)
    arc = np.asarray(arc, dtype=float)
    S = emb @ emb.T
    kmax = max(topk)
    hits = {k: 0 for k in topk}
    n = 0
    for i in range(len(emb)):
        b = int(np.searchsorted(arc, arc[i] - min_arc, side="right"))
        if b <= 0:
            continue
        positives = np.linalg.norm(gt[:b] - gt[i], axis=1) < radius
        if not positives.any():
            continue
        n += 1
        order = np.argsort(-S[i, :b])[:kmax]
        top_pos = positives[order]
        for k in topk:
            if top_pos[:k].any():
                hits[k] += 1
    return {
        "protocol": "temporal",
        "n_queries": int(n),
        "recall": {int(k): (hits[k] / n if n else float("nan")) for k in topk},
    }


# ── event-level loop-candidate protocol (KBS pr_eval.py) ──────────────────────

def _merge_pairs(pairs: Iterable[Tuple[int, int]], merge_gap: int = 30) -> List[Tuple[int, int]]:
    events: List[Tuple[int, int]] = []
    for j, i in sorted(pairs):
        if events and i - events[-1][1] <= merge_gap and j - events[-1][0] <= merge_gap:
            events[-1] = (min(events[-1][0], j), i)
        else:
            events.append((j, i))
    return events


def _oracle_events(
    p: np.ndarray,
    arc: np.ndarray,
    r: float = 5.0,
    d_arc: float = 50.0,
    merge_gap: int = 30,
    block: int = 500,
) -> List[Tuple[int, int]]:
    n = len(p)
    pairs: List[Tuple[int, int]] = []
    for s in range(0, n, block):
        ii = np.arange(s, min(s + block, n))
        for j0 in range(0, s, block):
            jj = np.arange(j0, min(j0 + block, s))
            d = np.linalg.norm(p[ii, None, :] - p[None, jj, :], axis=2)
            da = arc[ii, None] - arc[None, jj]
            m = (d < r) & (da > d_arc)
            rr, cc = np.nonzero(m)
            pairs += list(zip(jj[cc].tolist(), ii[rr].tolist()))
        # pairs inside the same block (row = later frame, column = earlier frame)
        if len(ii) > 1:
            d = np.linalg.norm(p[ii, None, :] - p[None, ii, :], axis=2)
            da = arc[ii, None] - arc[None, ii]
            lower = np.tril(np.ones((len(ii), len(ii)), dtype=bool), k=-1)
            m = (d < r) & (da > d_arc) & lower
            rr, cc = np.nonzero(m)
            pairs += list(zip(ii[cc].tolist(), ii[rr].tolist()))
    return _merge_pairs(pairs, merge_gap=merge_gap)


def _match_events(
    cand: List[Tuple[int, int]],
    oracle: List[Tuple[int, int]],
    p: np.ndarray,
    tol: float = 10.0,
) -> int:
    tp = 0
    used = set()
    for j, i in cand:
        for m_, (jo, io) in enumerate(oracle):
            if m_ in used:
                continue
            if np.linalg.norm(p[i] - p[io]) < tol and np.linalg.norm(p[j] - p[jo]) < tol:
                tp += 1
                used.add(m_)
                break
    return tp


def event_level_pr(
    emb: np.ndarray,
    gt: np.ndarray,
    arc: np.ndarray | None = None,
    taus: Sequence[float] = (0.6, 0.7, 0.8, 0.9, 0.94),
    min_score: float = 0.3,
    d_arc: float = 50.0,
    oracle_radius: float = 5.0,
    merge_gap: int = 30,
    match_tol: float = 10.0,
) -> Dict[str, object]:
    """Event-level precision / recall of top-1 past-frame candidates per tau."""
    emb = normalize_rows(emb)
    gt = np.asarray(gt, dtype=float)
    if arc is None:
        arc = arc_length(gt)
    arc = np.asarray(arc, dtype=float)

    oracle = _oracle_events(gt, arc, r=oracle_radius, d_arc=d_arc, merge_gap=merge_gap)
    S = emb @ emb.T
    cands: List[Tuple[int, int, float]] = []
    for i in range(len(emb)):
        b = int(np.searchsorted(arc, arc[i] - d_arc, side="right"))
        if b <= 0:
            continue
        row = S[i, :b]
        j = int(np.argmax(row))
        s = float(row[j])
        if s > min_score:
            cands.append((j, i, s))

    table = []
    for tau in taus:
        ev = _merge_pairs([(j, i) for j, i, s in cands if s >= tau], merge_gap=merge_gap)
        tp = _match_events(ev, oracle, gt, tol=match_tol)
        table.append(
            {
                "tau": float(tau),
                "n_events": len(ev),
                "tp": int(tp),
                "precision": float(tp / len(ev)) if ev else float("nan"),
                "recall": float(tp / len(oracle)) if oracle else float("nan"),
            }
        )
    return {"protocol": "event", "n_oracle": len(oracle), "table": table}
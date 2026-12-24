"""Three audit queries on the node-level experience map.

The map is the ``experiences.mat`` written next to each run: one record per
experience with a grid-cell pose, a head-direction, a visual-template id, an
experience-frame pose, and a list of links carrying a relative offset.  Three
questions are asked of it, all answerable from the released artifacts:

A1 spacing   -- are nodes spaced like places (no near-duplicates, no gaps)?
A2 closure   -- do the links join nodes that are actually close, and is the
                link relation symmetric?
A3 topology  -- does the map extend monotonically in birth order instead of
                folding back onto itself (the signature of a false loop)?

Read-only: nothing is written next to the data.

Usage:
    python experiments/map_audit/run_map_audit.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path("D:/bilm_tip/data/frames/NLM_Repro_Assets_20261128/datasets")
OUT = Path(__file__).resolve().parent / "results_map_audit.json"
SEQS = ["Town05", "Town03", "Town07", "Town10HD", "KITTI07", "KITTI09"]
PLACE_M = 10.0
GAP_M = 50.0


def _scalar(x) -> float:
    return float(np.ravel(x)[0]) if np.size(x) else 0.0


def load_map(seq: str):
    hits = list(ROOT.glob(f"{seq}Data*/slam_results/experiences.mat"))
    if not hits:
        return None
    E = sio.loadmat(str(hits[0]))["EXPERIENCES"][0]
    n = len(E)
    pos = np.zeros((n, 2))
    born = np.zeros(n)
    links: list[list[int]] = []
    for i, e in enumerate(E):
        x, y = _scalar(e["x_exp"]), _scalar(e["y_exp"])
        if x == 0.0 and y == 0.0:
            x, y = _scalar(e["x_gc"]), _scalar(e["y_gc"])
        pos[i] = (x, y)
        born[i] = _scalar(e["born_frame"])
        out = []
        for lk in np.ravel(e["links"]):
            if lk is None or not len(lk):
                continue
            out.append(int(np.ravel(lk[0])[0]))
        links.append(out)
    return {"n": n, "pos": pos, "born": born, "links": links}


def audit(m: dict) -> dict:
    pos, links, n = m["pos"], m["links"], m["n"]
    born = m["born"]
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)

    edges = {(i, j) for i in range(n) for j in links[i] if j != i and 0 <= j < n}
    sym = sum(1 for (i, j) in edges if (j, i) in edges)
    length = np.array([d[i, j] for (i, j) in edges]) if edges else np.zeros(1)
    deg = np.array([len(links[i]) for i in range(n)])

    # A3: how far each node is from the start, in birth order, relative to path length
    order = np.argsort(born)
    radial = np.linalg.norm(pos[order] - pos[order][0], axis=1)

    return {
        "n_nodes": int(n),
        "nn_median_m": round(float(np.median(nn)), 2),
        "nn_p05_m": round(float(np.percentile(nn, 5)), 2),
        "frac_nn_below_place": round(float((nn < PLACE_M).mean()), 3),
        "frac_nn_above_gap": round(float((nn > GAP_M).mean()), 3),
        "n_links": int(len(edges)),
        "links_per_node": round(float(deg.mean()), 2),
        "deg_zero_frac": round(float((deg == 0).mean()), 3),
        "symmetric_frac": round(float(sym / len(edges)), 3) if edges else 0.0,
        "link_len_median_m": round(float(np.median(length)), 2),
        "link_len_p95_m": round(float(np.percentile(length, 95)), 2),
        "radial_p50_m": round(float(np.median(radial)), 1),
        "radial_max_m": round(float(radial.max()), 1),
    }


def main() -> int:
    res = {}
    for seq in SEQS:
        m = load_map(seq)
        if m is None or m["n"] < 2:
            print(f"  skip {seq}: no experiences.mat")
            continue
        res[seq] = audit(m)
        r = res[seq]
        print(f"{seq:9s} n={r['n_nodes']:5d} nn={r['nn_median_m']:6.1f}m "
              f"links/node={r['links_per_node']:4.2f} sym={r['symmetric_frac']:.2f} "
              f"link_len={r['link_len_median_m']:6.1f}m radial={r['radial_max_m']:7.1f}m",
              flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
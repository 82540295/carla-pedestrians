"""Per-candidate decision trace for the three image-level gates.

For every candidate pair in the KITTI metric populations and in the four CARLA
town populations, record the first gate that refuses it (cosine similarity,
ORB geometry, patch agreement) or that it is accepted.  This extends the
two-column audit in the main paper to the geometry gate and reports true/false
counts, so a rejection is a decision record rather than an aggregate score.

The streak, orientation, frame/arc separation and cumulative-budget gates are
applied before this pooled candidate population is formed (they depend on
trajectory order and are documented in the paper's gate table); they are not
re-evaluated here.  Run from the repository root:

    python experiments/loop_closure/decision_trace.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LC = REPO / "experiments" / "loop_closure"
PAIRS = REPO / "experiments" / "vpr_external" / "pairs_kitti"

COS_MIN = 0.94
PATCH_MIN = 0.30
INL_MIN = 10
SHARE_MIN = 0.10
TOWNS = ("Town03", "Town05", "Town07", "Town10HD")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def add(counts: dict, gate: str, label: int) -> None:
    key = f"{gate}_{'true' if label else 'false'}"
    counts[key] = counts.get(key, 0) + 1


def summarise(counts: dict, n: int, positives: int) -> dict:
    out = {}
    for gate in ("cosine", "geometry", "patch", "accepted"):
        t = counts.get(f"{gate}_true", 0)
        f = counts.get(f"{gate}_false", 0)
        out[gate] = {"total": t + f, "true": t, "false": f}
    tp = out["accepted"]["true"]
    na = out["accepted"]["total"]
    out["summary"] = {
        "pairs": n,
        "positives": positives,
        "accepted": na,
        "true_accept": tp,
        "precision": round(tp / na, 4) if na else 0.0,
        "recall": round(tp / positives, 4) if positives else 0.0,
    }
    return out


def kitti(seq: str) -> dict:
    rows = read_csv(PAIRS / f"{seq}_metric.csv")
    feats = read_csv(LC / f"results_gatefeat_{seq}.csv")
    by_pair = {(int(r["qi"]), int(r["cj"])): r for r in feats}
    counts: dict[str, int] = {}
    n = positives = 0
    for r in rows:
        qi, cj = int(r["qi"]), int(r["cj"])
        lab = int(float(r["label"]))
        cos = float(r["cos"])
        frac = float(r["frac090"])
        n += 1
        positives += lab
        if cos < COS_MIN:
            gate = "cosine"
        else:
            g = by_pair.get((qi, cj))
            if g is None:
                raise KeyError(f"{seq}: missing geometry row for {qi},{cj}")
            inl = int(float(g["inl_10"]))
            matches = int(float(g["matches"]))
            ok_geo = inl >= INL_MIN and inl / max(matches, 1) >= SHARE_MIN
            if not ok_geo:
                gate = "geometry"
            elif frac < PATCH_MIN:
                gate = "patch"
            else:
                gate = "accepted"
        add(counts, gate, lab)
    return summarise(counts, n, positives)


def town(name: str) -> dict:
    rows = read_csv(LC / f"results_resample_full_{name}.csv")
    counts: dict[str, int] = {}
    n = positives = 0
    for r in rows:
        lab = int(float(r["label"]))
        n += 1
        positives += lab
        if float(r["cos"]) < COS_MIN:
            gate = "cosine"
        elif int(float(r["geo"])) == 0:
            gate = "geometry"
        elif float(r["frac090"]) < PATCH_MIN:
            gate = "patch"
        else:
            gate = "accepted"
        add(counts, gate, lab)
    return summarise(counts, n, positives)


def main() -> int:
    out = {}
    for seq in ("00", "05", "06"):
        out[f"KITTI{seq}"] = kitti(seq)
    for name in TOWNS:
        out[name] = town(name)
    (LC / "results_decision_trace.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    fields = ["sequence", "pairs", "positives", "cosine_total", "cosine_true",
              "geometry_total", "geometry_true", "patch_total", "patch_true",
              "accepted_total", "accepted_true", "precision", "recall"]
    with (LC / "results_decision_trace.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for name, d in out.items():
            c = d
            w.writerow([name, c["summary"]["pairs"], c["summary"]["positives"],
                        c["cosine"]["total"], c["cosine"]["true"],
                        c["geometry"]["total"], c["geometry"]["true"],
                        c["patch"]["total"], c["patch"]["true"],
                        c["accepted"]["total"], c["accepted"]["true"],
                        c["summary"]["precision"], c["summary"]["recall"]])
    for name, d in out.items():
        print(f"{name:9s} pairs={d['summary']['pairs']:5d} true={d['summary']['positives']:4d} | "
              f"cos reject {d['cosine']['total']:5d} (true {d['cosine']['true']:3d}) | "
              f"geo reject {d['geometry']['total']:5d} (true {d['geometry']['true']:3d}) | "
              f"patch reject {d['patch']['total']:5d} (true {d['patch']['true']:3d}) | "
              f"accepted {d['accepted']['total']:4d} (true {d['accepted']['true']:4d})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
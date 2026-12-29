"""Threshold sensitivity, gate-component ablation and label-free saturation monitor.

Everything here is scored from candidate tables already produced by the
other loop-closure experiments; no frame is re-encoded and no threshold is
re-tuned.  The three outputs are:

* ``results_gate_sensitivity.csv`` -- cosine / patch / inlier-share sweeps on
  the same candidate populations;
* ``results_gate_ablation.csv`` -- cosine-only, cosine+ORB, cosine+patch and
  full conjunction on one row per sequence;
* ``results_saturation_monitor.csv`` -- standalone geometric-gate acceptance
  rate (computed without labels), which separates the selective KITTI regime
  from the saturated CARLA-town regime.

Recall in the new tables is against all true edges in the sequence's candidate
population.  This differs from the conditional geometry recall in
Supplementary Table S4 on KITTI, where the denominator is the true edges
surviving the 0.94 similarity gate; the cosine-only arm accounts for the
difference.

    python experiments/loop_closure/gate_study.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
LC = REPO / "experiments" / "loop_closure"
KITTI_FULL = REPO / "experiments" / "vpr_external" / "pairs_kitti"

KITTI = ("00", "05", "06")
TOWNS = ("Town03", "Town05", "Town07", "Town10HD")
ORDER = ("00", "05", "06", "Town03", "Town05", "Town07", "Town10HD")
DEPLOYED = {"cos": 0.94, "patch": 0.30, "inl_min": 10, "inl_share": 0.10}
MONITOR_THRESHOLD = 0.25  # 25%; low and high regimes are separated by >45 points

COS_GRID = [round(x, 2) for x in np.arange(0.80, 0.981, 0.01)]
PATCH_GRID = [round(x, 2) for x in np.arange(0.05, 0.601, 0.01)]
SHARE_GRID = [round(x, 2) for x in np.arange(0.02, 0.601, 0.01)]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def arr(rows: list[dict[str, str]], key: str, cast=float) -> np.ndarray:
    return np.array([cast(float(r[key])) for r in rows])


def pr(sel: np.ndarray, y: np.ndarray) -> tuple[int, int, float, float]:
    sel = np.asarray(sel, dtype=bool)
    y = np.asarray(y, dtype=bool)
    n = int(sel.sum())
    tp = int((sel & y).sum())
    npos = int(y.sum())
    return n, tp, (tp / n if n else 0.0), (tp / npos if npos else 0.0)


def load_kitti(seq: str) -> dict[str, np.ndarray]:
    full = read_rows(KITTI_FULL / f"{seq}_metric.csv")
    gate = read_rows(LC / f"results_gatefeat_{seq}.csv")

    gate_keys = {(int(float(r["qi"])), int(float(r["cj"]))) for r in gate}
    full_keys = {
        (int(float(r["qi"])), int(float(r["cj"])))
        for r in full
        if float(r["cos"]) >= DEPLOYED["cos"] - 1e-9
    }
    if full_keys != gate_keys:
        raise AssertionError(f"gate file and cos>=0.94 rows disagree on sequence {seq}")

    n = len(full)
    y = np.zeros(n, dtype=bool)
    cos = np.zeros(n, dtype=float)
    frac = np.zeros(n, dtype=float)
    geo = np.zeros(n, dtype=bool)
    inl = np.zeros(n, dtype=int)
    matches = np.zeros(n, dtype=int)

    by_key = {
        (int(float(r["qi"])), int(float(r["cj"]))): r
        for r in gate
    }
    for i, r in enumerate(full):
        key = (int(float(r["qi"])), int(float(r["cj"])))
        y[i] = int(float(r["label"])) == 1
        cos[i] = float(r["cos"])
        frac[i] = float(r["frac090"])
        if key in by_key:
            g = by_key[key]
            if abs(float(g["frac090"]) - frac[i]) > 5e-5:
                raise AssertionError(f"patch score differs on sequence {seq} pair {key}")
            m = int(float(g["matches"]))
            k = int(float(g["inl_10"]))
            matches[i] = m
            inl[i] = k
            geo[i] = bool(k >= DEPLOYED["inl_min"] and k / max(m, 1) >= DEPLOYED["inl_share"])

    return {"y": y, "cos": cos, "frac": frac, "geo": geo, "inl": inl, "matches": matches}


def load_town(name: str) -> dict[str, np.ndarray]:
    rows = read_rows(LC / f"results_resample_full_{name}.csv")
    return {
        "y": arr(rows, "label", int) == 1,
        "cos": arr(rows, "cos"),
        "frac": arr(rows, "frac090"),
        "geo": arr(rows, "geo", int) == 1,
        "inl": arr(rows, "inliers", int),
        "matches": arr(rows, "matches", int),
    }


def build_sensitivity(data: dict[str, dict[str, np.ndarray]]) -> list[dict]:
    out: list[dict] = []
    for seq in ORDER:
        d = data[seq]
        y = d["y"]
        group = "KITTI" if seq in KITTI else "CARLA"
        npos = int(y.sum())

        for t in COS_GRID:
            n, tp, p, r = pr(d["cos"] >= t, y)
            out.append({
                "panel": "cosine", "sequence": seq, "group": group,
                "threshold": f"{t:.2f}", "accepted": n, "true_accept": tp,
                "positives": npos, "precision": f"{p:.4f}", "recall": f"{r:.4f}",
                "accept_rate": f"{n / max(len(y), 1):.4f}",
            })

        base = (d["cos"] >= DEPLOYED["cos"] - 1e-9) & d["geo"]
        for t in PATCH_GRID:
            n, tp, p, r = pr(base & (d["frac"] >= t), y)
            out.append({
                "panel": "patch", "sequence": seq, "group": group,
                "threshold": f"{t:.2f}", "accepted": n, "true_accept": tp,
                "positives": npos, "precision": f"{p:.4f}", "recall": f"{r:.4f}",
                "accept_rate": f"{n / max(len(y), 1):.4f}",
            })

        share = d["inl"] / np.maximum(d["matches"], 1)
        base = d["cos"] >= DEPLOYED["cos"] - 1e-9
        for t in SHARE_GRID:
            sel = base & (d["inl"] >= DEPLOYED["inl_min"]) & (share >= t)
            n, tp, p, r = pr(sel, y)
            out.append({
                "panel": "inlier_share", "sequence": seq, "group": group,
                "threshold": f"{t:.2f}", "accepted": n, "true_accept": tp,
                "positives": npos, "precision": f"{p:.4f}", "recall": f"{r:.4f}",
                "accept_rate": f"{n / max(len(y), 1):.4f}",
            })
    return out


def build_ablation(data: dict[str, dict[str, np.ndarray]]) -> list[dict]:
    out: list[dict] = []
    for seq in ORDER:
        d = data[seq]
        y = d["y"]
        npos = int(y.sum())
        base = d["cos"] >= DEPLOYED["cos"] - 1e-9
        patch = d["frac"] >= DEPLOYED["patch"] - 1e-9
        arms = (
            ("cosine", base),
            ("cosine+ORB", base & d["geo"]),
            ("cosine+patch", base & patch),
            ("full", base & d["geo"] & patch),
        )
        for arm, sel in arms:
            n, tp, p, r = pr(sel, y)
            out.append({
                "sequence": seq,
                "group": "KITTI" if seq in KITTI else "CARLA",
                "candidates": len(y),
                "positives": npos,
                "arm": arm,
                "accepted": n,
                "true_accept": tp,
                "precision": f"{p:.4f}",
                "recall": f"{r:.4f}",
            })
    return out


def build_monitor(data: dict[str, dict[str, np.ndarray]]) -> list[dict]:
    rows: list[dict] = []

    # KITTI 00/05/06: new ORB-only audit on 500 sampled candidate pairs each.
    orb_path = LC / "results_orb_saturation_kitti.csv"
    if orb_path.exists():
        for r in read_rows(orb_path):
            seq = r["sequence"]
            rows.append({
                "sequence": seq,
                "group": "KITTI",
                "pool": "500 sampled candidate pairs",
                "pairs": int(r["pairs"]),
                "geometric_accepted": int(r["accepted"]),
                "geometric_accept_rate": f"{float(r['accept_rate']):.4f}",
                "geometric_precision": f"{float(r['precision']):.4f}",
                "geometric_recall": f"{float(r['recall']):.4f}",
                "monitor_regime": "saturated" if float(r["accept_rate"]) >= MONITOR_THRESHOLD else "selective",
                "source": "results_orb_saturation_kitti.csv",
            })

    # KITTI 07/09: existing fixed 3,000-pair audit (ORB-only, same gate rule).
    sat_path = LC / "results_saturation.csv"
    if sat_path.exists():
        for r in read_rows(sat_path):
            if r["sequence"] not in ("KITTI07", "KITTI09"):
                continue
            rows.append({
                "sequence": r["sequence"].replace("KITTI", "KITTI "),
                "group": "KITTI",
                "pool": "3,000-pair fixed audit",
                "pairs": int(r["pairs"]),
                "geometric_accepted": int(round(float(r["accept_rate"]) * int(r["pairs"]))),
                "geometric_accept_rate": f"{float(r['accept_rate']):.4f}",
                "geometric_precision": f"{float(r['precision']):.4f}",
                "geometric_recall": f"{float(r['recall']):.4f}",
                "monitor_regime": "saturated" if float(r["accept_rate"]) >= MONITOR_THRESHOLD else "selective",
                "source": "results_saturation.csv",
            })

    # CARLA towns: standalone geometric gate over the moving-frame draw.
    for name in TOWNS:
        d = data[name]
        n, tp, p, r = pr(d["geo"], d["y"])
        rate = n / max(len(d["y"]), 1)
        rows.append({
            "sequence": name,
            "group": "CARLA",
            "pool": "moving-frame draw",
            "pairs": len(d["y"]),
            "geometric_accepted": n,
            "geometric_accept_rate": f"{rate:.4f}",
            "geometric_precision": f"{p:.4f}",
            "geometric_recall": f"{r:.4f}",
            "monitor_regime": "saturated" if rate >= MONITOR_THRESHOLD else "selective",
            "source": "results_resample_full_*.csv",
        })

    order_key = {
        "00": 0, "05": 1, "06": 2, "KITTI 07": 3, "KITTI 09": 4,
        "Town03": 5, "Town05": 6, "Town07": 7, "Town10HD": 8,
    }
    rows.sort(key=lambda x: order_key.get(x["sequence"], 99))
    return rows


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def fmt_pct(x: float) -> str:
    return f"{100.0 * x:.1f}"


def main() -> int:
    data = {s: load_kitti(s) for s in KITTI}
    data.update({t: load_town(t) for t in TOWNS})

    sensitivity = build_sensitivity(data)
    ablation = build_ablation(data)
    monitor = build_monitor(data)

    write_csv(
        LC / "results_gate_sensitivity.csv", sensitivity,
        ["panel", "sequence", "group", "threshold", "accepted", "true_accept",
         "positives", "precision", "recall", "accept_rate"],
    )
    write_csv(
        LC / "results_gate_ablation.csv", ablation,
        ["sequence", "group", "candidates", "positives", "arm", "accepted",
         "true_accept", "precision", "recall"],
    )
    write_csv(
        LC / "results_saturation_monitor.csv", monitor,
        ["sequence", "group", "pool", "pairs", "geometric_accepted",
         "geometric_accept_rate", "geometric_precision", "geometric_recall",
         "monitor_regime", "source"],
    )

    # Summary at the deployed operating points, plus the monitor-selected action.
    def at_ablation(seq: str, arm: str) -> dict:
        r = next(x for x in ablation if x["sequence"] == seq and x["arm"] == arm)
        return {
            "accepted": r["accepted"],
            "precision": float(r["precision"]),
            "recall": float(r["recall"]),
        }

    selected_action = {}
    for seq in ORDER:
        r = next(x for x in monitor if x["sequence"] == seq)
        arm = "full" if r["monitor_regime"] == "saturated" else "cosine+ORB"
        selected_action[seq] = {
            "monitor_accept_rate": float(r["geometric_accept_rate"]),
            "monitor_regime": r["monitor_regime"],
            "selected_arm": arm,
            **at_ablation(seq, arm),
        }

    summary = {
        "deployed": DEPLOYED,
        "monitor_threshold": MONITOR_THRESHOLD,
        "kitti": [s for s in KITTI],
        "towns": list(TOWNS),
        "ablation": {
            seq: {arm: at_ablation(seq, arm)
                  for arm in ("cosine", "cosine+ORB", "cosine+patch", "full")}
            for seq in ORDER
        },
        "sensitivity_at_deployed": {},
        "saturation_monitor": monitor,
        "selected_action": selected_action,
    }
    for panel, thr in (("cosine", DEPLOYED["cos"]), ("patch", DEPLOYED["patch"]),
                       ("inlier_share", DEPLOYED["inl_share"])):
        rows = [r for r in sensitivity if r["panel"] == panel and abs(float(r["threshold"]) - thr) < 1e-9]
        summary["sensitivity_at_deployed"][panel] = {
            r["sequence"]: {
                "threshold": float(r["threshold"]),
                "accepted": r["accepted"],
                "precision": float(r["precision"]),
                "recall": float(r["recall"]),
            }
            for r in rows
        }

    with (LC / "results_gate_study.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    # Human-readable summary.
    lines = [
        "# Gate study: threshold sensitivity, component ablation and saturation monitor",
        "",
        "Generated by `experiments/loop_closure/gate_study.py` from existing candidate tables.",
        "Recall uses all true edges in the sequence's candidate population.",
        "",
        "## Ablation (precision / recall, %)",
        "",
        "| Sequence | Pos. | Cosine only | +ORB | +Patch | Full |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for seq in ORDER:
        npos = int(data[seq]["y"].sum())
        cells = []
        for arm in ("cosine", "cosine+ORB", "cosine+patch", "full"):
            r = at_ablation(seq, arm)
            cells.append(f"{fmt_pct(r['precision'])} / {fmt_pct(r['recall'])}")
        lines.append(f"| {seq} | {npos} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Label-free saturation monitor (standalone geometric gate, no similarity gate)",
        "",
        "| Sequence | Pool | Pairs | Geo accepted | Accept rate | Geo precision | Regime |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in monitor:
        lines.append(
            f"| {r['sequence']} | {r['pool']} | {r['pairs']} | {r['geometric_accepted']} | "
            f"{float(r['geometric_accept_rate']) * 100:.1f}% | "
            f"{float(r['geometric_precision']) * 100:.1f}% | {r['monitor_regime']} |"
        )

    lines += [
        "",
        f"Rule: geometric acceptance rate >= {MONITOR_THRESHOLD:.0%} -> geometry is saturated, "
        "enable the patch gate; otherwise keep the cosine+ORB gate.",
        "",
        "| Sequence | Regime | Selected arm | Precision | Recall |",
        "|---|---|---|---:|---:|",
    ]
    for seq in ORDER:
        a = selected_action[seq]
        lines.append(
            f"| {seq} | {a['monitor_regime']} | {a['selected_arm']} | "
            f"{a['precision'] * 100:.1f}% | {a['recall'] * 100:.1f}% |"
        )
    lines += [
        "",
        "Note: KITTI 07/09 monitor rows come from the existing 3,000-pair audit; "
        "KITTI 00/05/06 from the 500-pair audit written by `orb_saturation_sample.py`; "
        "CARLA towns from the moving-frame draw.",
    ]
    (LC / "GATE_STUDY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("wrote results_gate_sensitivity.csv, results_gate_ablation.csv, "
          "results_saturation_monitor.csv, results_gate_study.json, GATE_STUDY.md")
    for seq in ORDER:
        a = at_ablation(seq, "full")
        print(f"{seq:8s} full P={a['precision']*100:5.1f}% R={a['recall']*100:5.1f}% "
              f"| monitor={selected_action[seq]['monitor_regime']:9s} "
              f"action={selected_action[seq]['selected_arm']:12s} "
              f"P={selected_action[seq]['precision']*100:5.1f}% "
              f"R={selected_action[seq]['recall']*100:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
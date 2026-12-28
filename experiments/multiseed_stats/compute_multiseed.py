#!/usr/bin/env python3
"""Repeat-run statistics for the TIP repeat tables.

Three repeat sets, all collected with every parameter frozen and only the CARLA
traffic seed changed:

1. **Town05 fixed-start route, five complete repeats** (seeds 2003, 2005-2008;
   seeds 2001/2002/2004 aborted and are logged, not scored).
   ``data/town05_repeats.csv``: per-run Sim(3) ATE RMSE (m) of VO, EKF core,
   EKF+scale (scale branch, loop line off) and Full (scale + loop line).
   ``data/town05_repeats_run_log.csv`` records which seeds completed.
2. **Closed-loop Town01 turnaround, six repeats** (turn_s1..turn_s6).
   ``data/closed_loop_turnaround_n6.csv``: per-run anchored full-Sim(3)
   terminal drift (m) with a 400-frame skip and a 500-frame anchor, for the
   EKF core, EKF+scale, the loop line with the re-anchoring operator disabled
   (``NLM(S2off)``) and the deployed loop line (``NLM(S2on)``).
3. **Town03 / Town10HD fixed-start repeats (P2 repeat set, 2026-12-07)**:
   four seeds each (1-4), 5 000 frames, traffic 20/20, fixed start pose.
   ``data/p2_town03_town10_repeats.csv``: per-run Sim(3) ATE RMSE (m) of VO,
   EKF+scale (all eight replays ran with the depth-scale head active) and the
   loop line (S2off, PR head on; the full-system row for the fixed-start town
   configuration).  The unscaled EKF core was not replayed in this batch and is
   not reported.

For every method the script reports mean +/- sample std (ddof = 1), median and
range.  For the pre-declared paired questions it reports the paired difference
``a - b``, the one-sided Wilcoxon signed-rank p-value (exact null distribution
for these n) and a percentile bootstrap CI of the paired median.

Outputs (next to this script):
  results_multiseed.json   full numeric results
  MULTISEED.md             markdown tables
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np  # noqa: E402

from bilm import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# (json key, display name, CSV column) -- Town05 repeats, Sim(3) ATE RMSE in metres
TOWN05_METHODS = [
    ("vo", "VO", "vo_sim3"),
    ("ekf", "EKF", "ekf_sim3"),
    ("ekf_scale", "EKF+scale", "ekfscale_sim3"),
    ("full", "Full (scale + loop line)", "nlm_sim3"),
]
# paired questions: (a, b) tests "a smaller than b" (one-sided)
TOWN05_PAIRS = [("full", "ekf_scale"), ("full", "ekf"), ("ekf_scale", "ekf"), ("ekf", "vo")]

CL_METHODS = [
    ("EKF", "EKF core"),
    ("EKF+scale", "EKF+scale"),
    ("NLM(S2off)", "Loop line, re-anchoring off"),
    ("NLM(S2on)", "Loop line (deployed)"),
]
CL_PAIRS = [
    ("NLM(S2on)", "EKF"),
    ("NLM(S2on)", "EKF+scale"),
    ("NLM(S2on)", "NLM(S2off)"),
    ("EKF+scale", "EKF"),
]

# P2 repeat set (Town03 / Town10HD, seeds 1-4) -- Sim(3) ATE RMSE in metres
P2_METHODS = [
    ("vo", "VO", "vo_sim3"),
    ("ekf_scale", "EKF+scale", "ekf_scale_sim3"),
    ("full", "Full (S2off)", "full_sim3"),
]
P2_PAIRS = [("full", "ekf_scale"), ("ekf_scale", "vo")]
P2_MAP_ORDER = ["Town03", "Town10HD"]


def _read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def town05_block(data_dir: str) -> dict:
    rows = _read_csv(os.path.join(data_dir, "town05_repeats.csv"))
    log = _read_csv(os.path.join(data_dir, "town05_repeats_run_log.csv"))
    complete = sorted(int(r["seed"]) for r in log if str(r.get("ok", "")).strip() == "1")
    seeds = [int(r["seed"]) for r in rows]
    if seeds != complete:
        raise ValueError(f"town05_repeats.csv seeds {seeds} != completed runs {complete}")
    by_seed = {int(r["seed"]): {k: float(r[k]) for k in r if k != "seed"} for r in rows}

    methods = {}
    for key, _name, col in TOWN05_METHODS:
        vals = [by_seed[s][col] for s in seeds]
        methods[key] = {"column": col, "per_seed": vals, "summary": stats.summarize(vals)}

    pairs = []
    for a, b in TOWN05_PAIRS:
        va = [by_seed[s][TOWN05_METHODS[[m[0] for m in TOWN05_METHODS].index(a)][2]] for s in seeds]
        vb = [by_seed[s][TOWN05_METHODS[[m[0] for m in TOWN05_METHODS].index(b)][2]] for s in seeds]
        d = np.asarray(va, float) - np.asarray(vb, float)
        r = stats.paired_wilcoxon(va, vb, alternative="less")
        r["bootstrap_median_ci"] = stats.bootstrap_median_ci(d)
        pairs.append({"a": a, "b": b, **r})
    return {
        "seeds": seeds,
        "n": len(seeds),
        "aborted_seeds": sorted(int(r["seed"]) for r in log if str(r.get("ok", "")).strip() != "1"),
        "methods": methods,
        "paired": pairs,
    }


def closed_loop_block(data_dir: str) -> dict:
    rows = _read_csv(os.path.join(data_dir, "closed_loop_turnaround_n6.csv"))
    tags = list(dict.fromkeys(r["tag"] for r in rows))
    table = {}
    for r in rows:
        table.setdefault(r["method"], {})[r["tag"]] = r

    methods = {}
    for key, _name in CL_METHODS:
        per = table[key]
        vals = [float(per[t]["anc_term"]) for t in tags]
        drift = [float(per[t]["drift_pct"]) for t in tags]
        methods[key] = {
            "per_run_terminal_m": vals,
            "summary": stats.summarize(vals),
            "drift_pct_mean": float(np.mean(drift)),
        }

    pairs = []
    for a, b in CL_PAIRS:
        va = [float(table[a][t]["anc_term"]) for t in tags]
        vb = [float(table[b][t]["anc_term"]) for t in tags]
        d = np.asarray(va, float) - np.asarray(vb, float)
        r = stats.paired_wilcoxon(va, vb, alternative="less")
        r["bootstrap_median_ci"] = stats.bootstrap_median_ci(d)
        pairs.append({"a": a, "b": b, **r})

    rec = [float(table["EKF"][t]["anc_term"]) / float(table["NLM(S2on)"][t]["anc_term"]) for t in tags]
    recovery = {
        "per_run": rec,
        "min": float(min(rec)),
        "median": float(np.median(rec)),
        "max": float(max(rec)),
    }
    return {"runs": tags, "n": len(tags), "methods": methods, "paired": pairs, "recovery_ekf_over_loop": recovery}


def p2_block(data_dir: str) -> dict:
    rows = _read_csv(os.path.join(data_dir, "p2_town03_town10_repeats.csv"))
    maps = [m for m in P2_MAP_ORDER if any(r["map"] == m for r in rows)]
    by_map = {}
    for mp in maps:
        mrows = [r for r in rows if r["map"] == mp]
        seeds = [int(r["seed"]) for r in mrows]
        methods = {}
        for key, _name, col in P2_METHODS:
            vals = [float(r[col]) for r in mrows]
            methods[key] = {"column": col, "per_seed": vals, "summary": stats.summarize(vals)}
        pairs = []
        for a, b in P2_PAIRS:
            ca = P2_METHODS[[m[0] for m in P2_METHODS].index(a)][2]
            cb = P2_METHODS[[m[0] for m in P2_METHODS].index(b)][2]
            va = [float(r[ca]) for r in mrows]
            vb = [float(r[cb]) for r in mrows]
            d = np.asarray(va, float) - np.asarray(vb, float)
            r = stats.paired_wilcoxon(va, vb, alternative="less")
            r["bootstrap_median_ci"] = stats.bootstrap_median_ci(d)
            pairs.append({"a": a, "b": b, **r})
        by_map[mp] = {
            "n": len(seeds),
            "runs": [r["run"] for r in mrows],
            "seeds": seeds,
            "frames": [int(r["frames"]) for r in mrows],
            "gt_len_m": [float(r["gt_len_m"]) for r in mrows],
            "methods": methods,
            "paired": pairs,
        }
    return {"maps": maps, "by_map": by_map}


def _fmt_pm(s):
    return f"{s['mean']:.2f} ± {s['std']:.2f}"


def _fmt_range(s):
    return f"{s['min']:.2f}–{s['max']:.2f}"


def _fmt_p(p):
    if p is None or not np.isfinite(p):
        return "–"
    return f"{p:.4f}" if p >= 1e-4 else f"{p:.2e}"


def write_markdown(res: dict, path: str) -> None:
    t5 = res["town05_repeats"]
    cl = res["closed_loop"]
    L = []
    L.append("# Repeat-run statistics\n")
    L.append("Generated by `experiments/multiseed_stats/compute_multiseed.py` from the per-run CSVs in `data/`.")
    L.append("`std` is the sample standard deviation (ddof = 1); paired tests are one-sided Wilcoxon")
    L.append("signed-rank on the per-run differences (`a − b`, exact null distribution) with a seeded")
    L.append("percentile bootstrap CI of the paired median.\n")

    L.append(f"## 1. Town05 fixed-start route, {t5['n']} complete repeats (seeds {', '.join(map(str, t5['seeds']))})\n")
    L.append("Aborted seeds (not scored): " + ", ".join(map(str, t5["aborted_seeds"])) + ".\n")
    L.append("Sim(3) ATE RMSE (m):\n")
    L.append("| Method | n | Mean ± std | Median | Min–max |")
    L.append("|---|---:|---:|---:|---:|")
    for key, name, _col in TOWN05_METHODS:
        s = t5["methods"][key]["summary"]
        L.append(f"| {name} | {s['n']} | {_fmt_pm(s)} | {s['median']:.2f} | {_fmt_range(s)} |")
    L.append("\nPaired differences (m):\n")
    L.append("| Comparison (a − b) | n | Mean ± std | Median | a < b | W | one-sided p |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    names = {k: n for k, n, _ in TOWN05_METHODS}
    for pr in t5["paired"]:
        L.append(
            f"| {names[pr['a']]} − {names[pr['b']]} | {pr['n']} | {pr['mean_diff']:+.2f} ± {pr['std_diff']:.2f} | "
            f"{pr['median_diff']:+.2f} | {pr['n_a_lt_b']}/{pr['n']} | {pr['stat']:.1f} | {_fmt_p(pr['p'])} |"
        )

    L.append(f"\n## 2. Closed-loop Town01 turnaround, {cl['n']} repeats (turn_s1..turn_s{cl['n']})\n")
    L.append("Anchored full-Sim(3) terminal drift (m), 400-frame skip, 500-frame anchor:\n")
    L.append("| Method | n | Mean ± std | Median | Min–max | Drift % (mean) |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for key, name in CL_METHODS:
        m = cl["methods"][key]
        s = m["summary"]
        L.append(
            f"| {name} | {s['n']} | {_fmt_pm(s)} | {s['median']:.2f} | {_fmt_range(s)} | {m['drift_pct_mean']:.1f} |"
        )
    L.append("\nPaired differences (m):\n")
    L.append("| Comparison (a − b) | n | Mean ± std | Median | Bootstrap 95% CI of median | a < b | W | one-sided p |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    cl_names = dict(CL_METHODS)
    for pr in cl["paired"]:
        ci = pr["bootstrap_median_ci"]
        L.append(
            f"| {cl_names[pr['a']]} − {cl_names[pr['b']]} | {pr['n']} | {pr['mean_diff']:+.2f} ± {pr['std_diff']:.2f} | "
            f"{pr['median_diff']:+.2f} | [{ci['lo']:+.1f}, {ci['hi']:+.1f}] | {pr['n_a_lt_b']}/{pr['n']} | "
            f"{pr['stat']:.1f} | {_fmt_p(pr['p'])} |"
        )
    rec = cl["recovery_ekf_over_loop"]
    L.append(
        f"\nRecovery factor (EKF core terminal drift ÷ loop-line terminal drift, same run): "
        f"median {rec['median']:.1f}×, range {rec['min']:.1f}–{rec['max']:.1f}×."
    )

    p2 = res["p2_repeats"]
    L.append("\n## 3. Town03 / Town10HD fixed-start repeats (P2 repeat set, 4 seeds each, 2026-12-07)\n")
    L.append("Traffic 20 vehicles / 20 pedestrians, fixed start pose, 5 000 frames per run; only the")
    L.append("traffic seed (1–4) changes. Sim(3) ATE RMSE (m). All eight runs were replayed")
    L.append("with the depth-scale head active, so the EKF row is the scale-corrected EKF")
    L.append("(EKF+scale of Table III) and the loop line (re-anchoring off, S2off) is the")
    L.append("full-system row for the fixed-start town configuration; the unscaled core was")
    L.append("not replayed in this batch and is not listed.\n")
    p2names = {k: n for k, n, _ in P2_METHODS}
    for mp in p2["maps"]:
        b = p2["by_map"][mp]
        L.append(f"### {mp}, {b['n']} repeats ({', '.join(b['runs'])})\n")
        L.append("| Method | n | Mean ± std | Median | Min–max |")
        L.append("|---|---:|---:|---:|---:|")
        for key, name, _col in P2_METHODS:
            s = b["methods"][key]["summary"]
            L.append(f"| {name} | {s['n']} | {_fmt_pm(s)} | {s['median']:.2f} | {_fmt_range(s)} |")
        L.append("\nPaired differences (m):\n")
        L.append("| Comparison (a − b) | n | Mean ± std | Median | a < b | W | one-sided p |")
        L.append("|---|---:|---:|---:|---:|---:|---:|")
        for pr in b["paired"]:
            L.append(
                f"| {p2names[pr['a']]} − {p2names[pr['b']]} | {pr['n']} | {pr['mean_diff']:+.2f} ± {pr['std_diff']:.2f} | "
                f"{pr['median_diff']:+.2f} | {pr['n_a_lt_b']}/{pr['n']} | {pr['stat']:.1f} | {_fmt_p(pr['p'])} |"
            )
        L.append("")
    L.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--json", default=os.path.join(HERE, "results_multiseed.json"))
    ap.add_argument("--md", default=os.path.join(HERE, "MULTISEED.md"))
    args = ap.parse_args(argv)

    res = {
        "sources": {
            "town05_repeats": "data/town05_repeats.csv",
            "town05_repeats_run_log": "data/town05_repeats_run_log.csv",
            "closed_loop": "data/closed_loop_turnaround_n6.csv",
            "p2_repeats": "data/p2_town03_town10_repeats.csv",
        },
        "town05_repeats": town05_block(args.data_dir),
        "closed_loop": closed_loop_block(args.data_dir),
        "p2_repeats": p2_block(args.data_dir),
    }
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    write_markdown(res, args.md)

    t5 = res["town05_repeats"]
    print("Town05 repeats (Sim(3) ATE RMSE, m):")
    for key, name, _ in TOWN05_METHODS:
        s = t5["methods"][key]["summary"]
        print(f"  {name:28s} {s['mean']:.2f} ± {s['std']:.2f}  [{s['min']:.2f}, {s['max']:.2f}]")
    cl = res["closed_loop"]
    print("Closed-loop turnaround (anchored terminal drift, m):")
    for key, name in CL_METHODS:
        s = cl["methods"][key]["summary"]
        print(f"  {name:28s} {s['mean']:.2f} ± {s['std']:.2f}  median {s['median']:.2f}  [{s['min']:.2f}, {s['max']:.2f}]")
    print("Paired Wilcoxon (one-sided, a < b):")
    names = {**{k: n for k, n, _ in TOWN05_METHODS}, **dict(CL_METHODS)}
    for blk, tag in ((t5, "t05"), (cl, "cl ")):
        for pr in blk["paired"]:
            print(
                f"  [{tag}] {names[pr['a']]} - {names[pr['b']]}: diff {pr['mean_diff']:+.2f} ± {pr['std_diff']:.2f}, "
                f"a<b {pr['n_a_lt_b']}/{pr['n']}, p={pr['p']:.4g}"
            )
    p2 = res["p2_repeats"]
    p2names = {k: n for k, n, _ in P2_METHODS}
    for mp in p2["maps"]:
        b = p2["by_map"][mp]
        print(f"P2 repeats, {mp} (Sim(3) ATE RMSE, m):")
        for key, name, _ in P2_METHODS:
            s = b["methods"][key]["summary"]
            print(f"  {name:28s} {s['mean']:.2f} ± {s['std']:.2f}  [{s['min']:.2f}, {s['max']:.2f}]")
        for pr in b["paired"]:
            print(
                f"  [{mp}] {p2names[pr['a']]} - {p2names[pr['b']]}: diff {pr['mean_diff']:+.2f} ± {pr['std_diff']:.2f}, "
                f"a<b {pr['n_a_lt_b']}/{pr['n']}, p={pr['p']:.4g}"
            )
    print(f"written: {args.json}\nwritten: {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#!/usr/bin/env python3
"""Reproduce the KBS-snapshot numbers from the released frames-free bundle.

This is the TIP-workspace counterpart of ``legacy/neuro/kbs/run_all_checks.py``. It
implements the checks on top of the :mod:`bilm` package (independent code path) and
compares against the frozen reference numbers in ``experiments/reference/``:

  A. Dataset table (``expected_values.json -> table1``): frame count, ground-truth length,
     Sim(3) ATE RMSE / terminal drift of the loop line, the EKF core and monocular VO,
     and the experience-map counts (nodes / templates / loop edges), for the five tuned
     sequences.
  B. Full metric grid (``se3_metrics.json``): for all six sequences and every
     configuration whose trajectory artifact is under the bundle, the five fields
     ``se3_rmse, se3_drift, sim3_rmse, sim3_drift, sim3_fitted_scale``.
  C. Closed-loop benchmark (``expected_values.json -> closed_loop``): ground-truth
     length / frame count / accepted loop events, terminal and RMSE error of the final
     loop line (``a_final/trajectories.mat:exp_trajectory``) and of the EKF core
     (``imu_aided_traj`` of the same file, or ``fusion_pose.txt`` when present), and the
     EKF/final error ratio. The pre-S2 trajectory (``a_final/exp_trajectory_preS2.txt``)
     is not part of the released frames-free bundle, so ``terminal_pres2`` is the only
     cell that still SKIPs.

Status vocabulary
-----------------
PASS       computed value matches the frozen reference within tolerance
FAIL       computed value differs from the reference
SKIP       reference is null, or the artifact needed to compute it is absent
KNOWN_GAP  mismatch on a cell where the released bundle is documented to hold an older
           or placeholder artifact (see ``KNOWN_BUNDLE_GAPS`` and the "What the released
           asset bundle covers" section of ``legacy/neuro/kbs/REPRODUCE.md``)

Exit code 0 when there is no FAIL, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from bilm import metrics, seqio, sequences  # noqa: E402

TOL = 0.011          # ATE / drift tolerance of the KBS check script
TOL_SCALE = 0.0011   # fitted Sim(3) scale, stored with 4 decimals
TOL_LEN = 0.5        # ground-truth path length (metres)

#: Cells where the released frames-free bundle is known to disagree with the frozen
#: reference numbers. Empty since the 2026-12-23 bundle patch: the Town05 full-system
#: trajectory and the 2026-12-01 KITTI09 re-run were restored from the original run tree
#: (see docs/REPRODUCE_TIP.md, "Bundle patches"). Anything that disagrees is now a FAIL.
KNOWN_BUNDLE_GAPS: Dict[tuple, str] = {}

_FIELDS = ("se3_rmse", "se3_drift", "sim3_rmse", "sim3_drift", "sim3_fitted_scale")


class Recorder:
    def __init__(self) -> None:
        self.checks: List[Dict[str, object]] = []

    def add(self, check_id: str, status: str, got=None, expected=None, detail: str = "") -> None:
        self.checks.append(
            {"id": check_id, "status": status, "got": got, "expected": expected, "detail": detail}
        )

    def value(self, check_id: str, got, expected, tol: float = TOL, known_gap: Optional[str] = None) -> None:
        if expected is None:
            self.add(check_id, "SKIP", got, expected, "reference value is null")
            return
        if got is None:
            self.add(check_id, "SKIP", None, expected, "artifact missing from the bundle")
            return
        if abs(float(got) - float(expected)) <= tol:
            self.add(check_id, "PASS", got, expected)
        elif known_gap:
            self.add(check_id, "KNOWN_GAP", got, expected, known_gap)
        else:
            self.add(check_id, "FAIL", got, expected)

    def counts(self) -> Dict[str, int]:
        out = {"PASS": 0, "FAIL": 0, "SKIP": 0, "KNOWN_GAP": 0}
        for c in self.checks:
            out[c["status"]] += 1
        return out


def _round(v: float, nd: int):
    return None if v is None else round(float(v), nd)


def run_checks(data_root: str, backup_root: Optional[str], reference_dir: str) -> Recorder:
    with open(os.path.join(reference_dir, "expected_values.json"), encoding="utf-8") as fh:
        expected = json.load(fh)
    with open(os.path.join(reference_dir, "se3_metrics.json"), encoding="utf-8") as fh:
        se3_ref = json.load(fh)

    rec = Recorder()

    # ── A. dataset table + Sim(3) cells of the five tuned sequences ────────────────
    for seq in sequences.TUNED_SEQUENCES:
        seq_dir = os.path.join(data_root, seq)
        ref = expected["table1"][seq]
        gt = seqio.load_ground_truth(seq_dir)
        if gt is None:
            rec.add(f"dataset/{seq}/ground_truth", "SKIP", detail="ground_truth.txt missing")
            continue
        rec.value(f"dataset/{seq}/frames", len(gt), ref["frames"], tol=0.011)
        rec.value(f"dataset/{seq}/gt_len_m", round(metrics.geometry.path_length(gt), 1), ref["gt_len_m"], tol=TOL_LEN)

        for config, key_rmse, key_drift in (
            ("NLM-loopline", "nlm_rmse", "nlm_drift"),
            ("EKF", "ekf_rmse", "ekf_drift"),
            ("VO", "vo_rmse", "vo_drift"),
        ):
            traj = seqio.load_trajectory(seq_dir, config)
            if traj is None:
                rec.value(f"table/{seq}/{config}/sim3_rmse", None, ref[key_rmse])
                rec.value(f"table/{seq}/{config}/sim3_drift", None, ref[key_drift])
                continue
            m = metrics.sim3_metrics(traj, gt)
            rec.value(f"table/{seq}/{config}/sim3_rmse", _round(m["rmse"], 2), ref[key_rmse])
            rec.value(f"table/{seq}/{config}/sim3_drift", _round(m["drift"], 2), ref[key_drift])

        stats = seqio.load_experience_stats(os.path.join(seq_dir, "slam_results", "experiences.mat"))
        for field, ref_key in (("nodes", "exp_nodes"), ("templates", "templates"), ("loop_edges", "loop_edges")):
            rec.value(
                f"table/{seq}/{field}",
                None if stats is None else stats[field],
                ref.get(ref_key),
            )

    # ── B. full metric grid (se3_metrics.json) ─────────────────────────────────────
    for seq in sequences.SEQUENCES:
        seq_dir = os.path.join(data_root, seq)
        row = se3_ref.get(seq)
        if not isinstance(row, dict):
            continue
        gt = seqio.load_ground_truth(seq_dir)
        if gt is None:
            continue
        for config in sequences.CONFIGS:
            exp = row.get(config)
            if not isinstance(exp, dict):
                continue  # configuration not reported for this sequence (e.g. KITTI, EKF+scale)
            if config == "EKF+scale":
                traj = None
                if backup_root and seq in sequences.SHORT_NAMES:
                    traj = seqio.load_ekf_scale(backup_root, sequences.SHORT_NAMES[seq])
            else:
                traj = seqio.load_trajectory(seq_dir, config)
            if traj is None:
                for field in _FIELDS:
                    rec.value(f"metrics/{seq}/{config}/{field}", None, exp.get(field))
                continue
            got = metrics.evaluate(traj, gt)
            for field in _FIELDS:
                if field == "sim3_fitted_scale":
                    rec.value(
                        f"metrics/{seq}/{config}/{field}",
                        _round(got[field], 4),
                        exp.get(field),
                        tol=TOL_SCALE,
                        known_gap=KNOWN_BUNDLE_GAPS.get((seq, config)),
                    )
                else:
                    rec.value(
                        f"metrics/{seq}/{config}/{field}",
                        _round(got[field], 2),
                        exp.get(field),
                        tol=TOL,
                        known_gap=KNOWN_BUNDLE_GAPS.get((seq, config)),
                    )

    # ── C. closed-loop benchmark (Town01 turnaround) ──────────────────────────────
    cl = expected["closed_loop"]
    cl_dir = os.path.join(data_root, cl["seq"])
    names = ("gt_len", "frames", "events", "terminal_final", "terminal_ekf",
             "terminal_pres2", "rmse_final", "rmse_ekf", "ratio")
    gt = seqio.load_ground_truth(cl_dir)
    if gt is None:
        for name in names:
            rec.add(f"closed_loop/{name}", "SKIP", detail="ground_truth.txt missing from the bundle")
        return rec
    a_final = os.path.join(cl_dir, "a_final")
    mat = os.path.join(a_final, "trajectories.mat")
    final = seqio.load_mat_trajectory(mat)
    if final is None:
        final = _load_txt_traj(os.path.join(a_final, "exp_trajectory.txt"))
    ekf = seqio.load_fusion_pose(cl_dir)
    if ekf is None:
        ekf = seqio.load_mat_trajectory(mat, "imu_aided_traj")
    pre = _load_txt_traj(os.path.join(a_final, "exp_trajectory_preS2.txt"))
    events = seqio.load_loop_event_frames(os.path.join(a_final, "loop_constraint_events.mat"))

    rec.value("closed_loop/gt_len", round(metrics.geometry.path_length(gt), 1), cl["gt_len_m"], tol=TOL_LEN)
    rec.value("closed_loop/frames", len(gt), cl["frames"], tol=0.011)
    rec.value("closed_loop/events", None if events is None else len(events), cl["events"], tol=0.011)

    m_final = None if final is None else metrics.anchored_metrics(final, gt)
    m_ekf = None if ekf is None else metrics.anchored_metrics(ekf, gt)
    m_pre = None if pre is None else metrics.anchored_metrics(pre, gt)
    rec.value("closed_loop/terminal_final", None if m_final is None else _round(m_final["terminal"], 2), cl["terminal"]["final"])
    rec.value("closed_loop/terminal_ekf", None if m_ekf is None else _round(m_ekf["terminal"], 2), cl["terminal"]["ekf"])
    rec.value("closed_loop/terminal_pres2", None if m_pre is None else _round(m_pre["terminal"], 2), cl["terminal"]["pres2"])
    rec.value("closed_loop/rmse_final", None if m_final is None else _round(m_final["rmse"], 2), cl["rmse"]["final"])
    rec.value("closed_loop/rmse_ekf", None if m_ekf is None else _round(m_ekf["rmse"], 2), cl["rmse"]["ekf"])
    ratio = None if (m_ekf is None or m_final is None) else m_ekf["terminal"] / m_final["terminal"]
    rec.value("closed_loop/ratio", None if ratio is None else _round(ratio, 2), cl["ratio"])
    return rec


def _load_txt_traj(path: str):
    import numpy as np

    if not os.path.exists(path):
        return None
    return np.loadtxt(path, delimiter=",", ndmin=2)[:, :3]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", required=True, help="<bundle>/datasets directory")
    ap.add_argument("--backup-root", default=None, help="<bundle>/baselines/_p11_backup_20261014")
    ap.add_argument("--reference-dir", default=os.path.join(REPO_ROOT, "experiments", "reference"))
    ap.add_argument("--json", default=None, help="write the full check report as JSON")
    args = ap.parse_args(argv)

    rec = run_checks(args.data_root, args.backup_root, args.reference_dir)
    counts = rec.counts()

    for c in rec.checks:
        if c["status"] in ("FAIL", "KNOWN_GAP"):
            print(f"  {c['status']:9s} {c['id']:56s} got={c['got']} expected={c['expected']}")
    print(
        f"\nsummary: PASS {counts['PASS']}  FAIL {counts['FAIL']}  "
        f"SKIP {counts['SKIP']}  KNOWN_GAP {counts['KNOWN_GAP']}"
    )
    if counts["FAIL"]:
        print("\nunexpected mismatches:")
        for c in rec.checks:
            if c["status"] == "FAIL":
                print(f"  ! {c['id']}: got {c['got']}, expected {c['expected']}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "data_root": os.path.abspath(args.data_root),
                    "backup_root": os.path.abspath(args.backup_root) if args.backup_root else None,
                    "summary": counts,
                    "known_bundle_gaps": {"%s/%s" % k: v for k, v in KNOWN_BUNDLE_GAPS.items()},
                    "checks": rec.checks,
                },
                fh,
                indent=2,
                ensure_ascii=False,
            )
        print(f"report written to {args.json}")
    return 0 if counts["FAIL"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
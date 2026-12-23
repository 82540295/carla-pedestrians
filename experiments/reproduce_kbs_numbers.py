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
  C. Closed-loop benchmark (``expected_values.json -> closed_loop``): only when the
     required artifacts (``fusion_pose.txt`` and ``a_final/exp_trajectory_preS2.txt``)
     are present; they are not in the released frames-free bundle, so those checks SKIP.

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
#: reference numbers. Anything else that disagrees is a real FAIL.
KNOWN_BUNDLE_GAPS = {
    ("Town05Data_IMU_Fusion", "NLM-fullsystem"):
        "bundle holds a copy of the loop-line run; the full-system trajectory is carried "
        "from the original run tree (REPRODUCE.md, asset-bundle coverage table)",
    ("KITTI09Data_IMU_Fusion", "VO"):
        "bundle holds the pre-2026-12-01 run; the reference row was regenerated from the "
        "raw drive (note on the KITTI09 row of se3_metrics.json)",
    ("KITTI09Data_IMU_Fusion", "EKF"):
        "bundle holds the pre-2026-12-01 run; the reference row was regenerated from the raw drive",
    ("KITTI09Data_IMU_Fusion", "NLM-loopline"):
        "bundle holds the pre-2026-12-01 run; the reference row was regenerated from the raw drive",
}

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

    # ── C. closed-loop benchmark (artifacts not in the frames-free bundle) ────────
    cl = expected["closed_loop"]
    cl_dir = os.path.join(data_root, cl["seq"])
    required = [
        os.path.join(cl_dir, "ground_truth.txt"),
        os.path.join(cl_dir, "fusion_pose.txt"),
        os.path.join(cl_dir, "a_final", "exp_trajectory.txt"),
        os.path.join(cl_dir, "a_final", "exp_trajectory_preS2.txt"),
    ]
    missing = [os.path.relpath(p, data_root) for p in required if not os.path.exists(p)]
    if missing:
        for name in ("terminal_final", "terminal_ekf", "terminal_pres2", "rmse_final", "rmse_ekf", "ratio"):
            rec.add(f"closed_loop/{name}", "SKIP", detail="artifact missing from the bundle: " + ", ".join(missing))
    else:
        gt = seqio.load_ground_truth(cl_dir)
        ekf = seqio.load_fusion_pose(cl_dir)
        final = seqio.load_mat_trajectory(os.path.join(cl_dir, "a_final", "trajectories.mat"))
        if final is None:
            final = _load_txt_traj(os.path.join(cl_dir, "a_final", "exp_trajectory.txt"))
        pre = _load_txt_traj(os.path.join(cl_dir, "a_final", "exp_trajectory_preS2.txt"))
        for label, traj in (("final", final), ("ekf", ekf), ("pres2", pre)):
            m = metrics.anchored_metrics(traj, gt)
            rec.value(f"closed_loop/terminal_{label}", _round(m["terminal"], 2), cl["terminal"][label])
        rec.value("closed_loop/rmse_final", _round(metrics.anchored_metrics(final, gt)["rmse"], 2), cl["rmse"]["final"])
        rec.value("closed_loop/rmse_ekf", _round(metrics.anchored_metrics(ekf, gt)["rmse"], 2), cl["rmse"]["ekf"])
        ratio = metrics.anchored_metrics(ekf, gt)["terminal"] / metrics.anchored_metrics(final, gt)["terminal"]
        rec.value("closed_loop/ratio", _round(ratio, 2), cl["ratio"])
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
"""Command-line entry point: ``python -m bilm <command>``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict

from . import __version__, manifest, metrics, seqio, sequences


def _cmd_evaluate(args: argparse.Namespace) -> int:
    seq_dir = os.path.abspath(args.sequence_dir)
    gt = seqio.load_ground_truth(seq_dir)
    if gt is None:
        print(f"error: ground_truth.txt not found under {seq_dir}", file=sys.stderr)
        return 2

    rows: Dict[str, Dict[str, float]] = {}
    print(f"{'config':14s} {'sim3_rmse':>9s} {'sim3_drift%':>11s} {'se3_rmse':>9s} {'se3_drift%':>10s} {'scale':>7s}")
    for config in sequences.CONFIGS:
        if config == "EKF+scale":
            continue
        traj = seqio.load_trajectory(seq_dir, config)
        if traj is None or len(traj) < 2:
            continue
        m = metrics.evaluate(traj, gt)
        rows[config] = {k: round(v, 4) for k, v in m.items()}
        print(
            f"{config:14s} {m['sim3_rmse']:9.2f} {m['sim3_drift']:11.2f} "
            f"{m['se3_rmse']:9.2f} {m['se3_drift']:10.2f} {m['sim3_fitted_scale']:7.4f}"
        )
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"sequence_dir": seq_dir, "configs": rows}, fh, indent=2)
    return 0


def _cmd_verify_manifest(args: argparse.Namespace) -> int:
    res = manifest.verify_manifest(os.path.abspath(args.bundle_root), args.manifest)
    print(f"manifest {args.manifest}: ok={res['ok']} bad={len(res['bad'])} missing={len(res['missing'])}")
    for rel in res["bad"]:
        print(f"  BAD     {rel}")
    for rel in res["missing"]:
        print(f"  MISSING {rel}")
    return 0 if not res["bad"] else 1


def _cmd_version(_: argparse.Namespace) -> int:
    print(f"bilm {__version__}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bilm", description="BILM research toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="evaluate the trajectories of one sequence directory")
    p_eval.add_argument("--sequence-dir", required=True)
    p_eval.add_argument("--json", default=None, help="write the metrics table as JSON")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_man = sub.add_parser("verify-manifest", help="verify a sha256sum-style manifest")
    p_man.add_argument("bundle_root")
    p_man.add_argument("--manifest", default="MANIFEST.sha256")
    p_man.set_defaults(func=_cmd_verify_manifest)

    p_ver = sub.add_parser("version", help="print the toolkit version")
    p_ver.set_defaults(func=_cmd_version)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
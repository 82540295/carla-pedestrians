"""Why was each loop candidate rejected? One first-failure reason per pair.

The paper claims the gate is auditable. That is only true if the record of a
rejection exists, so this tallies it: for every candidate row in the KITTI pair
files, the first gate that refused it, in the order the gate set is applied.

    python experiments/loop_closure/audit_gates.py
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PAIRS = REPO / "experiments" / "vpr_external" / "pairs_kitti"

COS_MIN = 0.90      # descriptor similarity
FRAC_MIN = 0.30     # patch agreement at the operating point
DIST_MIN = 10.0     # metres; a pair closer than this is not a loop


def audit(path: Path) -> dict:
    counts = Counter()
    rows = 0
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            rows += 1
            cos = float(r["cos"])
            frac = float(r["frac090"])
            dist = float(r["dist_m"])
            if cos < COS_MIN:
                counts["descriptor similarity"] += 1
            elif frac < FRAC_MIN:
                counts["patch agreement"] += 1
            elif dist < DIST_MIN:
                counts["passed gates, too close to be a loop"] += 1
            else:
                counts["accepted"] += 1
    return {"rows": rows, "counts": dict(counts)}


def main() -> int:
    out = {}
    for seq in ("00", "05", "06"):
        p = PAIRS / f"{seq}.csv"
        if not p.exists():
            continue
        out[seq] = audit(p)
        c = out[seq]["counts"]
        total = out[seq]["rows"]
        print(f"{seq}: {total} rows -> " + ", ".join(f"{k} {v}" for k, v in c.items()))
    dest = REPO / "experiments" / "loop_closure" / "results_gate_audit.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""Structural audit of the manuscript before a submission build.

Checks the things that broke during the number rewrite: duplicate labels, references that
point at nothing, references to tables and figures that have been deleted, and a list of
figures that still carry numbers from a population the paper has withdrawn.

    python tools/paper/audit_tex.py
"""
from __future__ import annotations

import collections
import re
from pathlib import Path

TEX = Path(__file__).resolve().parents[2] / "paper" / "bilm_tip.tex"

STALE = {
    "80.81": "old Town07 patch precision",
    "63.66": "old Town07 patch recall",
    "2.89": "old Town03 geometry precision",
    "2.78": "old Town05 geometry precision",
    "2.50": "old Town10HD geometry precision",
    "14.2": "old Town07 geometry precision",
    "55.4": "old Town05 acceptance",
    "66.2": "old Town03 acceptance",
    "82.4": "old Town07 acceptance",
    "32.41": "old Town03 patch precision",
    "42.68": "old Town05 patch precision",
    "85.94": "old Town10HD patch precision",
    "74.4": "old residual-share bin",
    "17.4": "old residual-share bin",
    "48.7": "old Town07 second-stage precision",
    "32,210": "old 10 m population size",
}


def main() -> int:
    text = TEX.read_text(encoding="utf-8")
    lines = text.split("\n")

    labels = re.findall(r"\\label\{([^}]+)\}", text)
    # tables pulled in with \input have their labels in another file
    inputs = re.findall(r"\\input\{([^}]+)\}", text)
    for name in inputs:
        rel = name if name.endswith(".tex") else name + ".tex"
        path = TEX.parent / rel
        if path.exists():
            labels += re.findall(r"\\label\{([^}]+)\}", path.read_text(encoding="utf-8"))
        else:
            print(f"input file missing: {rel}")
    dup = [k for k, v in collections.Counter(labels).items() if v > 1]
    refs = set(re.findall(r"\\(?:ref|eqref|figref)\{([^}]+)\}", text))
    missing = sorted(refs - set(labels))
    unused = sorted(set(labels) - refs)

    print(f"labels {len(labels)}, unique {len(set(labels))} (inputs: {inputs or 'none'})")
    print(f"duplicate labels: {dup or 'none'}")
    print(f"refs with no label: {missing or 'none'}")
    print(f"labels never referenced: {unused or 'none'}")

    print(f"tables {text.count(chr(92) + 'begin{table}')}, "
          f"figures {text.count(chr(92) + 'begin{figure}')}")
    for gone in ("tab:patchap", "tab:sgbaseline", "tab:ablation", "fig:patchpr"):
        print(f"  reference to deleted {gone}: {text.count(gone)}")

    print("figures still on a withdrawn population:")
    hits = 0
    for token, why in STALE.items():
        for i, line in enumerate(lines, 1):
            if token in line:
                print(f"  line {i}: {token} ({why}): {line.strip()[:110]}")
                hits += 1
    if not hits:
        print("  none")

    # Numbers that should agree with each other.
    for token, why in {
        "26.92": "Town03 patch precision (new)",
        "35.80": "Town05 patch precision (new)",
        "80.00": "Town10HD patch precision (new)",
        "58.97": "Town07 patch (new)",
        "11\\,213": "new town population",
        "11,213": "new town population",
    }.items():
        n = text.count(token)
        print(f"  {token!r} ({why}): {n} occurrences")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
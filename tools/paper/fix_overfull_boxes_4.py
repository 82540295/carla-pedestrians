"""Fourth pass: last 4.5 pt of the observation-branch table.

    python tools/paper/fix_overfull_boxes_4.py
"""
from __future__ import annotations

from pathlib import Path

TEX = Path(__file__).resolve().parents[2] / "paper" / "bilm_tip.tex"

EDITS = [
    ("\\footnotesize\n\\setlength{\\tabcolsep}{2pt}\n\\begin{tabular}{@{}clcr@{}}",
     "\\footnotesize\n\\setlength{\\tabcolsep}{1.5pt}\n\\begin{tabular}{@{}clcr@{}}"),
    ("3 & level prior on roll and pitch & 2 & 9.21 \\\\",
     "3 & level prior on roll, pitch & 2 & 9.21 \\\\"),
]


def main() -> int:
    text = TEX.read_text(encoding="utf-8")
    for old, new in EDITS:
        assert text.count(old) == 1, f"expected one: {old[:60]!r} found {text.count(old)}"
        text = text.replace(old, new, 1)
    TEX.write_text(text, encoding="utf-8")
    print("applied", len(EDITS), "edits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
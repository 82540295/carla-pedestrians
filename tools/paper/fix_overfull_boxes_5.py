"""Fifth pass: the last 1.5 pt of the observation-branch table.

    python tools/paper/fix_overfull_boxes_5.py
"""
from __future__ import annotations

from pathlib import Path

TEX = Path(__file__).resolve().parents[2] / "paper" / "bilm_tip.tex"

EDITS = [
    ("\\footnotesize\n\\setlength{\\tabcolsep}{1.5pt}\n\\begin{tabular}{@{}clcr@{}}",
     "\\footnotesize\n\\setlength{\\tabcolsep}{1.25pt}\n\\begin{tabular}{@{}clcr@{}}"),
    ("5 & re-anchored visual increment over 30 frames, scaled by $s$ & 2 & 13.82 \\\\",
     "5 & re-anchored visual increment, 30 frames, scaled by $s$ & 2 & 13.82 \\\\"),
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
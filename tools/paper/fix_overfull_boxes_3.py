"""Third pass on the last two overfull boxes: tighten the column spacing and drop
spaces around the slashes in the three data rows.

    python tools/paper/fix_overfull_boxes_3.py
"""
from __future__ import annotations

from pathlib import Path

TEX = Path(__file__).resolve().parents[2] / "paper" / "bilm_tip.tex"

EDITS = [
    # tab:branches: one step tighter between columns
    ("\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{@{}clcr@{}}",
     "\\footnotesize\n\\setlength{\\tabcolsep}{2pt}\n\\begin{tabular}{@{}clcr@{}}"),
    # tab:kitti_frontends: no spaces around slashes in the data rows
    ("DINOv2-S (frozen) & 82.0 / 68.1 & 0.681 / 0.667 / 0.624 & 0.571 / 0.664 / 0.524 \\\\",
     "DINOv2-S (frozen) & 82.0 / 68.1 & 0.681/0.667/0.624 & 0.571/0.664/0.524 \\\\"),
    ("DINOv2-S + VLAD   & 82.5 / 72.4 & 0.708 / 0.706 / 0.605 & 0.561 / 0.633 / 0.515 \\\\",
     "DINOv2-S + VLAD   & 82.5 / 72.4 & 0.708/0.706/0.605 & 0.561/0.633/0.515 \\\\"),
    ("CosPlace          & 84.2 / 73.3 & 0.798 / 0.727 / 0.859 & 0.571 / 0.646 / 0.559 \\\\",
     "CosPlace          & 84.2 / 73.3 & 0.798/0.727/0.859 & 0.571/0.646/0.559 \\\\"),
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
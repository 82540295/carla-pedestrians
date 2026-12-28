"""Second pass on the two overfull boxes that survived the first (font size was
already in effect for both tables, so the remaining width has to come out of the text).

    python tools/paper/fix_overfull_boxes_2.py
"""
from __future__ import annotations

from pathlib import Path

TEX = Path(__file__).resolve().parents[2] / "paper" / "bilm_tip.tex"

OLD_HDR = r"front end & R@1, 00 / 05 & AP $\rho$, 00 / 05 / 06 & AP $a_{tj}$, 00 / 05 / 06 \\"
NEW_HDR = r"front end & R@1 (00/05) & AP $\rho$ (00/05/06) & AP $a_{tj}$ (00/05/06) \\"

OLD_ROW = r"2 & visual-odometry displacement over the interval, scaled by $s$ & 2 & 9.21 \\"
NEW_ROW = r"2 & VO displacement over the interval, scaled by $s$ & 2 & 9.21 \\"

EDITS = [(OLD_HDR, NEW_HDR), (OLD_ROW, NEW_ROW)]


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
"""Strip the working-draft markers from the manuscript.

The header, the author footnote, the running head and two sentences still called the
manuscript a draft. Removes them, the unused \\pending macro (and the xcolor package it
alone needed), and updates the file header comment.

    python tools/paper/strip_draft_markers.py
"""
from __future__ import annotations

from pathlib import Path

TEX = Path(__file__).resolve().parents[2] / "paper" / "bilm_tip.tex"

OLD_HEADER = r"""%% ============================================================================
%%  BILM -- IEEE Transactions on Image Processing (TIP) working manuscript
%%  STATUS: DRAFT SKELETON for internal circulation. Not for submission yet.
%%  - Format: IEEEtran, journal, two-column, 10 pt.
%%  - Red [TBD: ...] markers = results/analyses that must be produced before
%%    submission (see docs/TIP_CHECKLIST.md and docs/REVISION_MAP.md).
%%  - Numbers that are NOT red are verified by experiments/reproduce_tip_numbers.py
%%    against the frames-free bundle (report: experiments/reproduce_report.json).
%% ============================================================================
"""

NEW_HEADER = r"""%% ============================================================================
%%  BILM -- IEEE Transactions on Image Processing (TIP) manuscript
%%  - Format: IEEEtran, journal, two-column, 10 pt.
%%  - Numbers are checked by tools/paper/check_numbers.py against the results tree;
%%    the structural audit is tools/paper/audit_tex.py.
%% ============================================================================
"""

EDITS = [
    (
        OLD_HEADER,
        NEW_HEADER,
    ),
    (
        "\\usepackage{xcolor}\n",
        "",
    ),
    (
        "% Draft markers (remove before submission)\n"
        "\\newcommand{\\pending}[1]{\\textcolor{red}{[TBD: #1]}}\n",
        "",
    ),
    (
        "\\thanks{Working manuscript skeleton for IEEE Transactions on Image Processing "
        "(internal draft; not for submission).}%\n",
        "",
    ),
    (
        "\\markboth{IEEE Transactions on Image Processing (working draft)}%",
        "\\markboth{IEEE Transactions on Image Processing}%",
    ),
    (
        "frames-free reproduction bundle regenerates the reported cells of this draft.",
        "frames-free reproduction bundle regenerates the reported cells of this paper.",
    ),
    (
        "The contributions of this draft are listed below.",
        "The contributions of this paper are listed below.",
    ),
]


def main() -> int:
    text = TEX.read_text(encoding="utf-8")
    for old, new in EDITS:
        assert text.count(old) == 1, f"expected exactly one of: {old[:60]!r} (found {text.count(old)})"
        text = text.replace(old, new, 1)

    assert "draft" not in text.lower().replace("draftsman", ""), "a 'draft' word survives"
    assert "\\pending" not in text and "TBD" not in text
    TEX.write_text(text, encoding="utf-8")
    print("stripped draft markers; manuscript is submission-labelled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
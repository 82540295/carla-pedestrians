"""Remove the five overfull boxes reported by the last build.

  eq:node_insert   35.1 pt too wide -> split over two lines (aligned)
  tab:branches     17.3 pt -> shorter wording, tighter columns
  tab:kitti_frontends 21.1 pt -> footnotesize
  tab:audit        23.6 pt -> footnotesize
  tab:lesion       50.8 pt -> column widths fitted to the 252 pt column

    python tools/paper/fix_overfull_boxes.py
"""
from __future__ import annotations

from pathlib import Path

TEX = Path(__file__).resolve().parents[2] / "paper" / "bilm_tip.tex"

OLD_EQ = r"""\begin{equation}
d_{\cos}(\phi_t,\phi_j)>\tau_{VT}\ \ \forall j\in\mathcal{E}
\quad\text{or}\quad
\bigl\|(\hat x_t,\hat y_t,\hat z_t)-(x_j,y_j,z_j)\bigr\|>d_{\mathrm{thresh}}
\label{eq:node_insert}
\end{equation}"""

NEW_EQ = r"""\begin{equation}
\begin{aligned}
&d_{\cos}(\phi_t,\phi_j)>\tau_{VT}\ \ \forall j\in\mathcal{E}\\
&\qquad\text{or}\qquad
\bigl\|(\hat x_t,\hat y_t,\hat z_t)-(x_j,y_j,z_j)\bigr\|>d_{\mathrm{thresh}}
\end{aligned}
\label{eq:node_insert}
\end{equation}"""

EDITS = [
    (OLD_EQ, NEW_EQ),
    # tab:branches
    ("\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}clcr@{}}",
     "\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{@{}clcr@{}}"),
    ("1$^{\\dagger}$ & yaw from integrated lateral acceleration (turning frames) & 1 & 3.84 \\\\",
     "1$^{\\dagger}$ & yaw from integrated lateral acceleration (turns) & 1 & 3.84 \\\\"),
    # tab:kitti_frontends
    ("\\label{tab:kitti_frontends}\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{@{}lccc@{}}",
     "\\label{tab:kitti_frontends}\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{@{}lccc@{}}"),
    # tab:audit
    ("\\label{tab:audit}\n\\small\n\\begin{tabular}{@{}lrrrrr@{}}",
     "\\label{tab:audit}\n\\footnotesize\n\\begin{tabular}{@{}lrrrrr@{}}"),
    # tab:lesion
    ("\\label{tab:lesion}\n\\small\n\\begin{tabular}{@{}p{2.6cm}p{3.1cm}p{4.1cm}@{}}",
     "\\label{tab:lesion}\n\\small\n\\setlength{\\tabcolsep}{5pt}\n"
     "\\begin{tabular}{@{}p{2.05cm}p{2.5cm}p{3.3cm}@{}}"),
]


def main() -> int:
    text = TEX.read_text(encoding="utf-8")
    for old, new in EDITS:
        assert text.count(old) == 1, f"expected exactly one of: {old[:70]!r} (found {text.count(old)})"
        text = text.replace(old, new, 1)
    TEX.write_text(text, encoding="utf-8")
    print("applied", len(EDITS), "edits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
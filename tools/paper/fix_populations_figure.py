"""Keep Fig. 8 (two populations), cite it, and make its caption and paragraph true.

The figure was the only graphic the body never referenced, and two sentences around it
did not survive a check against pairs_kitti/*_metric.csv:

  * the caption said "every true revisit is to its right" of the 0.30 agreement line.
    Of the true revisits above the 0.90 descriptor gate (871/375/204 on 00/05/06)
    only 162/66/72 pass 0.30 --- 18.6/17.6/35.3 percent. The figure itself shows the
    red bars to the left of the line.
  * the paragraph said "all 906, 410 and 215 true revisits survive the same threshold".
    906/410/215 is every revisit by label, not what the gate keeps; what it keeps is
    162/66/72 = 300 (Table tab:constraint_prec), and at the descriptor gate 0.90 it is
    871/375/204 that pass.

The figure is right and worth keeping: far look-alikes never reach the line (max
0.274) while the revisits straddle it. It is moved, with its paragraph, to the end of
the loop-closure subsection so the "comparison in Table tab:loop_closure" is directly
above, and the paragraph now cites the figure.

    python tools/paper/fix_populations_figure.py
"""
from __future__ import annotations

from pathlib import Path

TEX = Path(__file__).resolve().parents[2] / "paper" / "bilm_tip.tex"

FIG_START = "\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\linewidth]{patch_two_populations.pdf}"
FIG_END = "\\label{fig:populations}\n\\end{figure}\n\n"
PARA_START = "The numbers that make this concrete"
PARA_END = "than by a few percent.\n\n"
ANCHOR = "not changing the graph.\n\n"

NEW_FIG = r"""\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{patch_two_populations.pdf}
\caption{The two populations the gate has to separate, on the KITTI odometry pairs of
Section~\ref{sec:exp:loop}, both already above the $0.90$ descriptor gate. Grey:
pairs more than twenty metres apart, look-alikes that are not the same place. Red:
true revisits, within five metres and sixty degrees. The dashed line is the deployed
patch-agreement threshold of $0.30$. Every grey pair lies to its left (the largest
value among the $17\,791$ is $0.274$); the red population straddles it, and the
threshold keeps $162$, $66$ and $72$ of the $871$, $375$ and $204$ revisits.}
\label{fig:populations}
\end{figure}
"""

NEW_PARA = r"""Figure~\ref{fig:populations} draws the candidate pairs behind that comparison,
labelled by ground-truth distance. At the descriptor gate of $0.90$, sequences 00,
05 and 06 carry 9\,211, 5\,828 and 2\,752 candidate pairs that are further than
twenty metres apart --- look-alikes that are not the same place, and the majority of
all negatives. Patch agreement refuses every one of them, $100\%$ in each sequence:
not one of the $17\,791$ gets past $0.274$ against a threshold of $0.30$. The cost
sits on the other population. Of the 871, 375 and 204 true revisits that pass the
descriptor gate, the same threshold keeps 162, 66 and 72 --- $18.6$, $17.6$ and
$35.3$ percent, the 300 constraints of Table~\ref{tab:constraint_prec}. A descriptor
alone is not wrong about these pairs in the sense of ranking them first; it simply
cannot refuse them at a threshold that keeps the revisits. That is the whole job of
the second stage, and it is why the comparison in Table~\ref{tab:loop_closure} moves
by a factor of seven to twenty-seven rather than by a few percent.
"""


def main() -> int:
    text = TEX.read_text(encoding="utf-8")

    # --- cut the old figure block and the old paragraph --------------------------
    fig_start = text.index(FIG_START)
    fig_end = text.index(FIG_END, fig_start) + len(FIG_END)
    old_fig = text[fig_start:fig_end]

    para_start = text.index(PARA_START, fig_end - 1)
    para_end = text.index(PARA_END, para_start) + len(PARA_END)
    old_para = text[para_start:para_end]

    assert text[fig_start:para_end] == old_fig + old_para, "figure and paragraph are not adjacent"
    assert text.count(old_fig) == 1 and text.count(old_para) == 1, "blocks not unique"

    cut = text[:fig_start] + text[para_end:]
    assert cut.count(ANCHOR) == 1, f"anchor occurs {cut.count(ANCHOR)} times"
    new_block = ANCHOR + "\n" + NEW_PARA + "\n" + NEW_FIG + "\n"
    out = cut.replace(ANCHOR, new_block, 1)

    # --- assertions on the result ------------------------------------------------
    assert out.count("\\label{fig:populations}") == 1
    assert out.count("\\includegraphics[width=\\linewidth]{patch_two_populations.pdf}") == 1
    assert out.count("Figure~\\ref{fig:populations}") == 1
    assert "every true revisit is to its right" not in out
    assert "410 and 215 true revisits survive" not in out
    assert out.count("Table~\\ref{tab:loop_closure}") == 1
    assert out.index("not changing the graph.") < out.index(NEW_PARA) < out.index("Two limits on these numbers")

    TEX.write_text(out, encoding="utf-8")
    print("wrote", TEX)
    print("  moved figure + paragraph to follow 'not changing the graph.'")
    print("  new paragraph cites fig:populations; caption and numbers rewritten")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
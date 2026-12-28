"""The front-end transfer table, rebuilt on the moving-frame population.

The published table was assembled on the index-sampled draw with a <10 m definition of a true
edge, so its precision column could not be read against the gate table. This replaces the
subsection text and the table with the rebuild from experiments/vpr_external/transfer_moving.py:
top-10 shortlist per query, 50 m arc and 60 deg heading as before, candidates only from moving
frames, true edges at <5 m with the 5-20 m band excluded, all three retrievers re-encoded.

    python tools/paper/apply_transfer_moving.py
"""
from __future__ import annotations

from pathlib import Path

TEX = Path(__file__).resolve().parents[2] / "paper" / "bilm_tip.tex"


def main() -> int:
    t = TEX.read_text(encoding="utf-8")

    old = t[t.index("The previous two subsections move in opposite directions"):t.index(
        "\\begin{table}[t]\n\\centering\n\\caption{The same verifier on three candidate populations")]
    new = r"""The previous two subsections move in opposite directions: a trained descriptor
retrieves better, but the deployed gate was tuned on the frozen one. We
therefore rebuild the candidate population three times, once per retriever
scoring the ten candidates, and run the same verification stage over all three
(Table~\ref{tab:transfer}). The population is the moving-frame draw of
\S\ref{sec:exp:abl}, with the $50$\,m arc and $60^\circ$ heading constraints of
the deployed shortlist and true edges at $<5$\,m with the $5$--$20$\,m band
excluded. Town05 is the exception that proves the definition matters: under a
$<10$\,m rule its shortlists carried hits for all three retrievers, while under
the $5$\,m rule the frozen descriptor's shortlist holds no true edge at all
($0$ against $22$ and $47$ for CosPlace and EigenPlaces), because that retrace
runs $5$--$10$\,m off the original pass. The row therefore reads as a negative
control rather than as a comparison.

Threshold-free, the patch term transports. Its average precision inside the
CosPlace population is $0.870$ on Town07 against $0.848$ in the frozen one, and
$0.848$ inside the EigenPlaces population---the same ranking quality measured on
candidates it never proposed, because it is computed from DINOv2 tokens on both
sides and never looks at the retriever's score. The cosine does not transport:
inside the EigenPlaces population its own AP is $0.956$, the best of the three,
and the values still sit on a different scale.

Thresholded, the conjunction does not transport at all. On Town07 the deployed
$0.94$ keeps $99.7\%$ of the true edges under the frozen descriptor, $7.2\%$
under CosPlace and none under EigenPlaces, which ranks best of the three; at
$0.90$ with an agreement of $0.20$ the EigenPlaces column recovers to $100\%$
precision at $7.0\%$ recall, which is a different operating point and not the
deployed one. Town05 makes the point without a margin: the EigenPlaces
shortlist holds every revisit query and its cosine ranks them at AP $0.351$,
two orders of magnitude above the $0.003$ of CosPlace, yet neither deployed
threshold admits a single pair, because that descriptor's cosines live below
$0.9$ by construction. A constant copied across front ends is not a
conservative choice, it is a silent outage.

The patch term is not a free pass either. On KITTI~07 agreement at $0.20$ behind
a $0.90$ cosine lifts precision to $100\%$ under all three retrievers and pays
for it in recall---$11.8\%$ under CosPlace, $11.1\%$ under EigenPlaces---because
the real retrace runs $5$--$10$\,m off the original pass, the same-view reason
as \S\ref{sec:exp:patch}. The conclusion we take is procedural rather than
architectural: the verifier is transportable, the \emph{operating point} is not,
and a system that swaps its front end must recalibrate the cosine gate on its own
scale---or drop it and let the patch term carry the decision, at the cost of a
recall ceiling it cannot lift here (\S\ref{sec:discussion}).

"""
    t = t.replace(old, new)

    cap_old = ("\\caption{The same verifier on three candidate populations: the top-10 shortlist\n"
               "scored by the frozen DINOv2-S, by CosPlace or by EigenPlaces, identical protocol\n"
               "($10\\,000$ pairs for the towns, $2\\,210$ for KITTI~07). AP is within-population;\n"
               "P/R are at the deployed $0.94$ and at $0.90$ combined with agreement\n"
               "$\\ge0.20$. The DINOv2-S rows are the operating points of\n"
               "Table~\\ref{tab:gates}.}")
    cap_new = ("\\caption{The same verifier on three candidate populations: the top-10 shortlist\n"
               "scored by the frozen DINOv2-S, by CosPlace or by EigenPlaces, identical protocol on\n"
               "the moving-frame draw of \\S\\ref{sec:exp:abl}, $4\\,616$--$5\\,759$ pairs per town row\n"
               "and $2\\,099$--$2\\,121$ for KITTI~07. AP is within-population; P/R are at the\n"
               "deployed $0.94$ and at $0.90$ combined with agreement $\\ge0.20$. Town05 has no true\n"
               "edge at $<5$\\,m under the frozen descriptor, so its R@10 and AP are dashes.}")
    assert t.count(cap_old) == 1
    t = t.replace(cap_old, cap_new)

    rows_old = t[t.index("Town05   & DINOv2-S    & 62.0"):t.index("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n\\subsection{Repeat Runs")]
    rows_new = r"""Town05   & DINOv2-S    & --   & --    & --    & 0.0 / 0.0   & 0.0 / 0.0 \\
         & CosPlace    & 45.5 & 0.003 & 0.002 & 0.0 / 0.0   & 0.0 / 0.0 \\
         & EigenPlaces & 100.0 & 0.351 & 0.005 & 0.0 / 0.0   & 0.0 / 0.0 \\
Town07   & DINOv2-S    & 73.2 & 0.949 & 0.848 & 23.7 / 99.7 & 66.0 / 78.8 \\
         & CosPlace    & 74.7 & 0.985 & 0.870 & 100 / 7.2   & 100 / 54.9 \\
         & EigenPlaces & 83.1 & 0.956 & 0.848 & 0.0 / 0.0   & 100 / 7.0 \\
KITTI~07 & DINOv2-S    & 64.7 & 0.323 & 0.409 & 21.1 / 50.0 & 100 / 12.5 \\
         & CosPlace    & 64.7 & 0.652 & 0.389 & 100 / 11.8  & 100 / 11.8 \\
         & EigenPlaces & 70.6 & 0.667 & 0.368 & 0.0 / 0.0   & 100 / 11.1 \\
"""
    t = t.replace(rows_old, rows_new)

    old_c = ("and the same $0.94$ constant admits $1\\,856$ of\n"
             "$10\\,000$ candidate pairs under one front end and none under another")
    new_c = ("and the same $0.94$ constant keeps $99.7\\%$ of the true edges under\n"
             "the frozen descriptor, $7.2\\%$ under CosPlace and none under EigenPlaces")
    assert t.count(old_c) == 1, t.count(old_c)
    t = t.replace(old_c, new_c)

    TEX.write_text(t, encoding="utf-8")
    print("rewrote", TEX)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""Tighten the prose added by revise_v5.py so the page count does not grow.

Every replacement asserts a unique match; nothing here changes a number.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TEX = REPO / "paper" / "bilm_tip.tex"

PAIRS: list[tuple[str, str, str]] = [
    (
        "abstract",
        """complementary low- and high-pass responses: the design crossover is $10$\\,rad/s,
while on four recorded sequences the deployed gain measures a wider band,
crossing at $63$--$200$\\,rad/s with coherence $0.48$--$0.53$. Closed loop, the
loop line cuts anchored terminal drift on a closed CARLA turnaround from
$765.84\\pm24.57$\\,m to $15.23\\pm23.11$\\,m in all six repeats, and verified
loops cut the error of a drifting stereo front end by $30$--$59\\%$ on KITTI
odometry $00/05/06$. On fixed-start town routes the repeats show no established
margin for the loop line over the scale-corrected EKF (Town05 $p=0.78$) or over
the EKF core (Town03 $p=0.44$), and an untuned gate lowers held-out KITTI~09
shape error by 6.8\\%. An open,
frames-free reproduction bundle regenerates the reported cells of this paper.
""",
        """complementary low- and high-pass responses: the design crossover is $10$\\,rad/s,
while the deployed gain measures $63$--$200$\\,rad/s with coherence $0.48$--$0.53$.
Closed loop, the loop line cuts anchored terminal drift on a closed CARLA
turnaround from $765.84\\pm24.57$\\,m to $15.23\\pm23.11$\\,m in all six repeats, and
verified loops cut a drifting stereo front end's error by $30$--$59\\%$ on KITTI
odometry $00/05/06$; on fixed-start town routes the repeats show no established
margin over the scale-corrected EKF (Town05 $p=0.78$) or the EKF core (Town03
$p=0.44$). An untuned gate lowers held-out KITTI~09 shape error by 6.8\\%, and an
open, frames-free reproduction bundle regenerates the reported cells.
""",
    ),
    (
        "eq4 note",
        """with a design crossover $\\omega_c=10$\\,rad/s (a design intent; the gain the
filter actually applies is measured in Section~\\ref{sec:exp:abl} and is
wider-band), so $H_{\\mathrm{LP}}+H_{\\mathrm{HP}}=1$ at
all frequencies (\\figref{fig:fusion}).
""",
        """with a design crossover $\\omega_c=10$\\,rad/s (the design intent; the deployed
gain, measured in Section~\\ref{sec:exp:abl}, is wider-band), so
$H_{\\mathrm{LP}}+H_{\\mathrm{HP}}=1$ at all frequencies (\\figref{fig:fusion}).
""",
    ),
    (
        "table II caption",
        """\\caption{Deployed loop-closure gate set. The last two rows act on different
quantities: the geometry row is the $1.0$\\,px fundamental-matrix ORB match,
at least $10$ inliers and an inlier share of $0.10$; the patch row thresholds
the per-patch agreement $a_{tj}$ of Eq.~\\eqref{eq:patch-agree} at $0.30$, the
constant that belongs to the patch row and not to the ORB inlier share.}
""",
        """\\caption{Deployed loop-closure gate set. Geometry is the $1.0$\\,px ORB match
(at least $10$ inliers, inlier share $\\geq0.10$); the $0.30$ constant belongs to
the patch-agreement row, not to the ORB inlier share.}
""",
    ),
    (
        "IV-B text",
        """\\texttt{experiments/reproduce\\_tip\\_numbers.py}; the repeat-run statistics are
reported separately in Section~\\ref{sec:exp:repeats}.
The learned descriptor and matcher comparisons appear in
Tables~\\ref{tab:kitti}--\\ref{tab:matcher_swap}, \\ref{tab:desc} and
\\ref{tab:transfer} instead of as extra rows, because they are scored on the
same candidate population and are not end-to-end systems. The scale branch is
a CARLA-trained head and is not run on KITTI; adding it to the loop line gives
the full system, whose single-run values on the four towns are $18.07$ (Town05),
$15.31$ (Town03), $28.75$ (Town07) and $14.44$\\,m (Town10HD), and whose repeat
estimates are the Full rows of Table~\\ref{tab:repeats}.
""",
        """\\texttt{experiments/reproduce\\_tip\\_numbers.py}; repeat-run statistics are in
Section~\\ref{sec:exp:repeats}.
The learned descriptor and matcher comparisons appear in
Tables~\\ref{tab:kitti}--\\ref{tab:matcher_swap}, \\ref{tab:desc} and
\\ref{tab:transfer} instead of as extra rows, because they score the same
candidate population and are not end-to-end systems. The scale branch is a
CARLA-trained head and is not run on KITTI; with the loop line it forms the
full system, whose single runs on the four towns are $18.07$ (Town05), $15.31$
(Town03), $28.75$ (Town07) and $14.44$\\,m (Town10HD) and whose repeats are the
Full rows of Table~\\ref{tab:repeats}.
""",
    ),
    (
        "table III caption",
        """\\caption{Sim(3) ATE RMSE (m) on the six sequences (verified from the released
bundle; single runs). EKF+scale is the core with the depth-scale branch and is
run on the four CARLA towns only; the loop line is the core plus verified loop
edges without that branch. The town rows are archived single runs and the
repeat-run estimates are in Tables~\\ref{tab:repeats} and
\\ref{tab:p2repeats}; rigid SE(3) errors are released with the bundle.}
""",
        """\\caption{Sim(3) ATE RMSE (m) on the six sequences (released bundle; single
runs). EKF+scale is the core with the depth-scale branch (CARLA towns only);
the loop line is the core plus verified loops, without that branch. Town rows
are archived single runs; repeat estimates are in
Tables~\\ref{tab:repeats} and \\ref{tab:p2repeats}; rigid SE(3) errors are
released with the bundle.}
""",
    ),
    (
        "fig3 caption",
        """\\caption{Per-patch agreement separates genuine revisits from false loop
candidates. (a) Cosine similarity of the row-mean patch tokens down the $28$
patch rows for five example pairs; the residual of each pair is in the legend.
(b) Patch-by-patch agreement of two single example pairs: a true revisit
(frames $1065\\rightarrow7$, $17\\%$ of patches above $0.9$) and a false pair
($1101\\rightarrow148$, $1\\%$). Both are illustrative individuals, not the
population: over the moving-frame Town07 pairs the mean share above $0.9$ is
$48.4\\%$ for true pairs and $2.0\\%$ for false ones (\\S\\ref{sec:exp:patch}),
and the gate is calibrated on that population statistic, not on the examples.}
""",
        """\\caption{Per-patch agreement separates genuine revisits from false loop
candidates. (a) Row-mean patch cosine down the $28$ patch rows for five example
pairs, residuals in the legend. (b) Two single examples: a true revisit
(frames $1065\\rightarrow7$, $17\\%$ of patches above $0.9$) and a false pair
($1101\\rightarrow148$, $1\\%$). Population means over the moving-frame Town07
pairs are $48.4\\%$ (true) and $2.0\\%$ (false) (\\S\\ref{sec:exp:patch}); the
gates are calibrated on that statistic, not on these examples.}
""",
    ),
    (
        "D3 opening",
        """As a ranking score the patch term is not a better retrieval score on the town
populations or behind the trained front ends; it is a same-viewpoint test. The
one exception among the eight profiled rows of Table~\\ref{tab:transfer} is the
frozen descriptor on KITTI~07, where its average precision is $0.409$ against
$0.323$ for the cosine, a population in which the cosine orders badly. On the
resampled Town07 pairs the share above $0.9$ has a mean of $74.6\\%$ below
""",
        """As a ranking score the patch term is not a better retrieval score on the town
populations or behind the trained front ends; it is a same-viewpoint test, with
one exception among the eight rows of Table~\\ref{tab:transfer}: the frozen
descriptor on KITTI~07, where its average precision is $0.409$ against $0.323$
for the cosine. On the resampled Town07 pairs the share above $0.9$ has a mean of $74.6\\%$ below
""",
    ),
    (
        "fig4 caption opening",
        """\\caption{Rank-one accuracy of the full retrieval decision against the number of
proposals the verifier is allowed to inspect, pooled over the three sequences
whose top-10 shortlist holds a positive (Town05, Town07 and KITTI~07; $143$
queries: $44$, $76$ and $23$), with the retrieval positive defined as within
$10$\\,m as in Tables~\\ref{tab:vpr} and \\ref{tab:desc}, distinct from the
$<5$\\,m loop-verification positive of \\S\\ref{sec:exp:abl}. At one proposal
""",
        """\\caption{Rank-one accuracy of the full retrieval decision against the number of
proposals the verifier may inspect, pooled over Town05, Town07 and KITTI~07,
the three sequences whose top-10 shortlist holds a positive ($143$ queries:
$44$, $76$, $23$); the retrieval positive is $10$\\,m as in
Tables~\\ref{tab:vpr} and \\ref{tab:desc}, distinct from the $<5$\\,m
loop-verification positive of \\S\\ref{sec:exp:abl}. At one proposal
""",
    ),
    (
        "IV-E protocol",
        """$50$\\,m back along the ground-truth path, and a retrieved frame counts as a
hit when it lies within $10$\\,m of the query along the ground-truth trajectory.
This $10$\\,m retrieval positive is the protocol of this subsection and of
Tables~\\ref{tab:kitti}--\\ref{tab:matcher_swap}, distinct from the $<5$\\,m
loop-verification positive of \\S\\ref{sec:exp:abl}. The frozen DINOv2-S
descriptor is used exactly as in Section~\\ref{sec:exp:patch}. No parameter is
retuned for this benchmark.
""",
        """$50$\\,m back along the ground-truth path; a retrieved frame is a hit when it
lies within $10$\\,m of the query along that path. This $10$\\,m retrieval
positive is the protocol of this subsection and
Tables~\\ref{tab:kitti}--\\ref{tab:matcher_swap}, distinct from the $<5$\\,m
loop-verification positive of \\S\\ref{sec:exp:abl}. The frozen DINOv2-S
descriptor is used as in Section~\\ref{sec:exp:patch}. No parameter is
retuned for this benchmark.
""",
    ),
    (
        "L1 cosine AP",
        """The cosine is not portable in
the same sense: its own average precision is $0.949$, $0.985$ and $0.956$ on
Town07 and $0.323$, $0.652$ and $0.667$ on KITTI~07 under the frozen, CosPlace
and EigenPlaces populations, and its scores sit on a different scale in each,
so a fixed threshold is calibrated to the retriever rather than to the pair.
""",
        """The cosine is not portable in
the same sense: its own AP is $0.949$, $0.985$ and $0.956$ on Town07 and
$0.323$, $0.652$ and $0.667$ on KITTI~07 under the three populations, and its
scores sit on a different scale in each, so a fixed threshold is calibrated to
the retriever rather than to the pair.
""",
    ),
    (
        "table XIV caption",
        """moving-frame draw of \\S\\ref{sec:exp:abl}. Row pair counts are shortlist pairs
(at most $10N_q$: $4\\,616$--$5\\,759$ for the Town05 and Town07 rows at $597$
and $512$ queries, $2\\,099$--$2\\,121$ for KITTI~07 at $215$ queries), not the
$2\\,784$--$2\\,819$ candidate pairs per town of \\S\\ref{sec:exp:abl}. AP is
within-population; P/R are at the deployed $0.94$ and at $0.90$ combined with
agreement $\\ge0.20$. Town05 has no true edge at $<5$\\,m under the frozen
descriptor, so its R@10 and AP are dashes.}
""",
        """moving-frame draw of \\S\\ref{sec:exp:abl}. Row pair counts are shortlist pairs
(at most $10N_q$: $4\\,616$--$5\\,759$ for Town05/Town07 at $597$ and $512$
queries, $2\\,099$--$2\\,121$ for KITTI~07 at $215$), not the $2\\,784$--$2\\,819$
candidate pairs per town of \\S\\ref{sec:exp:abl}. AP is within-population; P/R
are at the deployed $0.94$ and at $0.90$ combined with agreement $\\ge0.20$.
Town05 has no true edge at $<5$\\,m under the frozen descriptor, so its R@10
and AP are dashes.}
""",
    ),
    (
        "N3 all true",
        """precision at $58.97\\%$ recall there ($23$ pairs, every one of them a true
revisit). The $4.45\\%$ this population reported
""",
        """precision at $58.97\\%$ recall there ($23$ pairs, all true). The $4.45\\%$ this population reported
""",
    ),
    (
        "N4",
        """Town07 it accepts no true pair the geometric gate rejects and drops $16$ that
the gate keeps, and on KITTI its $0.30$ threshold would keep only $300$ of the
$1\\,302$ true edges of Table~\\ref{tab:gates} ($20.9\\%$, $19.5\\%$ and $37.9\\%$
recall on 00, 05 and 06), so the patch row is not deployed there. Saturation is
also local, not a property of a sequence---on the dense-block draw of three
towns (Town03, Town05 and Town10HD; Town07 was not run), at the densest revisit
region of each, the same gate reads $86.05\\%$ on Town05, $27.07\\%$ on Town03
and $3.16\\%$ on Town10HD---so the monitor has to run over a window. Neither
verifier repairs Town05, and in the saturated regime one accepted pair in forty
on Town03 is a true revisit.
""",
        """Town07 it accepts no true pair the geometric gate rejects and drops $16$ that
the gate keeps, and on KITTI a $0.30$ threshold would keep only $300$ of the
$1\\,302$ true edges of Table~\\ref{tab:gates} ($20.9\\%$, $19.5\\%$, $37.9\\%$
recall on 00/05/06), so the patch row is not deployed there. Saturation is also
local: on the dense-block draw of Town03, Town05 and Town10HD (Town07 not
run), at the densest revisit region of each, the gate reads $86.05\\%$ on
Town05, $27.07\\%$ on Town03 and $3.16\\%$ on Town10HD, so the monitor has to
run over a window. Neither verifier repairs Town05, and in the saturated
regime one accepted pair in forty on Town03 is a true revisit.
""",
    ),
    (
        "N5",
        """Table~\\ref{tab:gates} states the same result at one operating point for every
sequence, with each label recomputed under the loop-verification definition used
in \\S\\ref{sec:exp:patch} and here: a true edge is a pair within $5$\\,m with a
heading difference under $60^{\\circ}$ and the $5$--$20$\\,m band excluded. The
retrieval audits of Tables~\\ref{tab:vpr} and \\ref{tab:desc},
\\S\\ref{sec:exp:kitti}, \\S\\ref{sec:exp:transfer} and Fig.~\\ref{fig:cascade}
use a different, looser positive---a retrieval hit within $10$\\,m of the query
along the ground-truth path---because they score place recognition rather than
loop verification; the two definitions are stated where each is used and are not
interchangeable. Earlier versions of the gate table were built on inherited
label columns and on a $<10$\\,m definition of a true edge: those labels
disagree with ground truth on every sequence they cover, by $50$ edges on
Town05, $221$ on Town03, $171$ on Town07 and $80$ on KITTI~07, so the ranking
and precision figures computed from them are withdrawn rather than renumbered.
""",
        """Table~\\ref{tab:gates} states the same result at one operating point, with every
label under the loop-verification definition of \\S\\ref{sec:exp:patch}: a true
edge is a pair within $5$\\,m with heading difference under $60^{\\circ}$ and the
$5$--$20$\\,m band excluded. The retrieval audits of Tables~\\ref{tab:vpr} and
\\ref{tab:desc}, \\S\\ref{sec:exp:kitti}, \\S\\ref{sec:exp:transfer} and
Fig.~\\ref{fig:cascade} use a looser positive---a hit within $10$\\,m of the
query along the ground-truth path---because they score place recognition, not
loop verification, and each use states its definition. Earlier versions of the
gate table were built on inherited label columns and a $<10$\\,m definition:
those labels disagree with ground truth on every sequence they cover, by $50$
edges on Town05, $221$ on Town03, $171$ on Town07 and $80$ on KITTI~07, so the
figures computed from them are withdrawn rather than renumbered.
""",
    ),
]


def main() -> int:
    src = TEX.read_text(encoding="utf-8")
    for tag, old, new in PAIRS:
        n = src.count(old)
        assert n == 1, f"{tag}: expected 1 occurrence, found {n}"
        src = src.replace(old, new)
    TEX.write_text(src, encoding="utf-8")
    print(f"applied {len(PAIRS)} tightening edits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
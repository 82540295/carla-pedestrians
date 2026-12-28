"""Apply the v5 review revisions to paper/bilm_tip.tex.

Every replacement asserts that the exact old text occurs exactly once, so a
re-run after a partial edit fails loudly instead of editing the wrong place.

    python tools/paper/revise_v5.py
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TEX = REPO / "paper" / "bilm_tip.tex"

EDITS: list[tuple[str, str, str]] = []


def edit(tag: str, old: str, new: str) -> None:
    EDITS.append((tag, old, new))


# ---------------------------------------------------------------------------
# Abstract (P0-1 gates, P0-2 10 rad/s, P0-3 five of six)
# ---------------------------------------------------------------------------
edit(
    "A1 abstract gate list",
    """DINOv2 patch tokens, and a loop candidate is accepted only when descriptor
similarity, temporal persistence, orientation agreement, frame separation,
cumulative correction budget, and ORB inlier share all pass. A per-patch
""",
    """DINOv2 patch tokens, and a loop candidate is accepted only when descriptor
similarity, temporal persistence, orientation agreement, frame separation,
arc separation, cumulative correction budget, ORB inlier share and per-patch
agreement all pass. A per-patch
""",
)

edit(
    "A2 abstract fusion + trajectory claims",
    """The ventral identity
stream, gated by a dorsal structure stream, feeds a ten-state EKF in which visual
and vestibular velocity estimates are fused in the frequency domain with
complementary low- and high-pass responses crossing at $10$\\,rad/s.
On four CARLA towns and two KITTI sequences the loop line
reduces Sim(3) ATE RMSE on five of six sequences, and an untuned gate lowers
held-out KITTI~09 shape error by 6.8\\%. An open,
frames-free reproduction bundle regenerates the reported cells of this paper.
""",
    """The ventral identity
stream, gated by a dorsal structure stream, feeds a ten-state EKF in which visual
and vestibular velocity estimates are fused in the frequency domain with
complementary low- and high-pass responses: the design crossover is $10$\\,rad/s,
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
)

# ---------------------------------------------------------------------------
# Introduction: contributions and cross references (P0-1, P0-2, P1-1, P1-14)
# ---------------------------------------------------------------------------
edit(
    "C1 contribution 1 gate list",
    """share; a candidate is accepted only if similarity, persistence, orientation,
separation, correction budget and inlier share pass together. A true revisit puts $48.4\\%$ of its $1036$ patch pairs above $0.9$ agreement, a false
""",
    """share; a candidate is accepted only if similarity, persistence, orientation,
frame and arc separation, correction budget, inlier share ($\\geq0.10$, at least
$10$ inliers) and per-patch agreement ($\\geq0.30$) pass together. A true revisit puts $48.4\\%$ of its $1036$ patch pairs above $0.9$ agreement, a false
""",
)

edit(
    "C2 SuperGlue citation",
    """\\item \\textbf{A front end priced against a learned matcher.} On the candidate pairs shared with SuperPoint--SuperGlue, the cheap stage keeps every
""",
    """\\item \\textbf{A front end priced against a learned matcher.} On the candidate pairs shared with SuperPoint--SuperGlue \\cite{superpoint2018,superglue2020}, the cheap stage keeps every
""",
)

edit(
    "C3 contribution 3",
    """nominal crossover of $\\omega_c=10$\\,rad/s, so slow visual motion and fast
inertial transients are weighted without arbitration; Section~\\ref{sec:exp:patch}
measures the response the deployed Kalman gain actually applies, which is
wider-band than the design curve and is reported as such.
The ablation is against the variants of the same code --- pure visual, pure inertial, and the full core --- and not against ORB-SLAM3, VINS-Fusion or OpenVINS. Those systems are tuned for their own sensor suites; running them here would require re-tuning this core as well, and the comparison would then measure the tuning. Section~VI states this as the boundary of the claim.
""",
    """nominal crossover of $\\omega_c=10$\\,rad/s, so slow visual motion and fast
inertial transients are weighted without arbitration; Section~\\ref{sec:exp:abl}
measures the response the deployed Kalman gain actually applies: on four
sequences the estimated crossover is $63$--$200$\\,rad/s with coherence
$0.48$--$0.53$, wider-band than the design curve, and it is reported as such.
The ablation is against the variants of the same code --- pure visual, pure inertial, and the full core --- and not against ORB-SLAM3, VINS-Fusion or OpenVINS. Those systems are tuned for their own sensor suites; running them here would require re-tuning this core as well, and the comparison would then measure the tuning. Section~\\ref{sec:discussion} states this as the boundary of the claim.
""",
)

edit(
    "I1 Section VI -> V (a)",
    "one off on purpose and reports what that costs, and Section~VI names the one step a",
    "one off on purpose and reports what that costs, and Section~\\ref{sec:discussion} names the one step a",
)

edit(
    "I2 Sections II and II-B -> II-A and II-B",
    "literature on which the architecture draws is cited in Sections~\\ref{sec:related} and II-B.",
    "literature on which the architecture draws is cited in Sections~II-A and II-B.",
)

edit(
    "I3 Section VI -> V (b)",
    "and that boundary is stated in Section~VI rather than left to the reader.",
    "and that boundary is stated in Section~\\ref{sec:discussion} rather than left to the reader.",
)

# ---------------------------------------------------------------------------
# Method: Eq. (4) design-intent note and Welch citation (P0-2, P1-15)
# ---------------------------------------------------------------------------
edit(
    "M1 Eq. (4) design intent",
    """with a design crossover $\\omega_c=10$\\,rad/s, so $H_{\\mathrm{LP}}+H_{\\mathrm{HP}}=1$ at
all frequencies (\\figref{fig:fusion}).
""",
    """with a design crossover $\\omega_c=10$\\,rad/s (a design intent; the gain the
filter actually applies is measured in Section~\\ref{sec:exp:abl} and is
wider-band), so $H_{\\mathrm{LP}}+H_{\\mathrm{HP}}=1$ at
all frequencies (\\figref{fig:fusion}).
""",
)

edit(
    "M2 Welch cite + section ref + wording",
    """The crossover is a design value, and Section~\\ref{sec:exp} measures what the
deployed filter actually does rather than assuming it. The response is estimated
from the recorded signals by Welch's method: with $d_t=v^{\\mathrm{vis}}_t-v^{\\mathrm{imu}}_t$
as input and $r_t=v^{\\mathrm{fused}}_t-v^{\\mathrm{imu}}_t$ as output, the transfer
estimate $\\hat H(\\omega)=S_{rd}(\\omega)/S_{dd}(\\omega)$ is fitted to the
low-pass magnitude of \\eqref{eq:complement}, with the magnitude-squared coherence
reported alongside so that a fit on incoherent bins is visible as such. The
estimate is formed on the same 20\\,Hz cadence as the filter, with the sample rate
of each sequence taken from its own timestamps rather than assumed. The measured
crossover is reported in Section~\\ref{sec:exp} together with its coherence; it is
not $10$\\,rad/s, and the manuscript says so instead of quoting the design value
as a result.
""",
    """The crossover here is a design intent, and Section~\\ref{sec:exp:abl} measures what the
deployed filter actually does rather than assuming it. The response is estimated
from the recorded signals by Welch's method \\cite{welch1967}: with $d_t=v^{\\mathrm{vis}}_t-v^{\\mathrm{imu}}_t$
as input and $r_t=v^{\\mathrm{fused}}_t-v^{\\mathrm{imu}}_t$ as output, the transfer
estimate $\\hat H(\\omega)=S_{rd}(\\omega)/S_{dd}(\\omega)$ is fitted to the
low-pass magnitude of \\eqref{eq:complement}, with the magnitude-squared coherence
reported alongside so that a fit on incoherent bins is visible as such. The
estimate is formed on the same 20\\,Hz cadence as the filter, with the sample rate
of each sequence taken from its own timestamps rather than assumed. The measured
crossover is reported in Section~\\ref{sec:exp:abl} together with its coherence; it is
not $10$\\,rad/s, and we quote the measured value rather than the design one.
""",
)

# ---------------------------------------------------------------------------
# Table II: deployed gate set (P0-1)
# ---------------------------------------------------------------------------
edit(
    "G1 Table II caption and rows",
    """\\caption{Deployed loop-closure gate set.}
\\label{tab:gateconst}
\\begin{tabular}{@{}lll@{}}
\\toprule
Gate & Quantity & Constant \\\\
\\midrule
Similarity     & $\\rho_{tj}$              & $\\geq 0.94$ \\\\
Persistence    & streak                   & $\\geq 15$ frames \\\\
Orientation    & $|\\Delta\\psi|$           & $\\leq 60^\\circ$ \\\\
Separation     & $t-j$                    & $\\geq 300$ frames \\\\
Arc separation & EKF-odometry arc         & $\\geq 50$\\,m \\\\
Budget         & $\\sum_i |c_i|$           & $\\leq 35$\\,m \\\\
Geometry       & ORB inlier share         & $\\geq 0.30$ \\\\
\\bottomrule
\\end{tabular}
""",
    """\\caption{Deployed loop-closure gate set. The last two rows act on different
quantities: the geometry row is the $1.0$\\,px fundamental-matrix ORB match,
at least $10$ inliers and an inlier share of $0.10$; the patch row thresholds
the per-patch agreement $a_{tj}$ of Eq.~\\eqref{eq:patch-agree} at $0.30$, the
constant that belongs to the patch row and not to the ORB inlier share.}
\\label{tab:gateconst}
\\begin{tabular}{@{}lll@{}}
\\toprule
Gate & Quantity & Constant \\\\
\\midrule
Similarity     & $\\rho_{tj}$              & $\\geq 0.94$ \\\\
Persistence    & streak                   & $\\geq 15$ frames \\\\
Orientation    & $|\\Delta\\psi|$           & $\\leq 60^\\circ$ \\\\
Separation     & $t-j$                    & $\\geq 300$ frames \\\\
Arc separation & EKF-odometry arc         & $\\geq 50$\\,m \\\\
Budget         & $\\sum_i |c_i|$           & $\\leq 35$\\,m \\\\
Geometry       & ORB inliers / inlier share & $\\geq 10$ / $\\geq 0.10$ \\\\
Patch agreement & $a_{tj}$ of Eq.~\\eqref{eq:patch-agree} & $\\geq 0.30$ \\\\
\\bottomrule
\\end{tabular}
""",
)

# ---------------------------------------------------------------------------
# IV-A / IV-B / Table III (P0-3, P1-14, P0-7)
# ---------------------------------------------------------------------------
edit(
    "A4 alignment sentence",
    """The evaluated set is the six sequences of Section~\\ref{sec:exp}. EuRoC and TartanAir are not included: the filter constants are fixed across all runs by design, and re-sweeping them for a different sensor suite would change the object under test rather than extend it. Trajectory error is reported under two alignment calibers:
SE(3) rigid alignment (tests metric scale) and Sim(3) alignment (shape only);
terminal drift is the final aligned position error over ground-truth path
length.
""",
    """The evaluated set is the six sequences of Section~\\ref{sec:exp}. EuRoC and TartanAir are not included: the filter constants are fixed across all runs by design, and re-sweeping them for a different sensor suite would change the object under test rather than extend it. Trajectory error is reported under Sim(3) alignment (shape and scale); terminal drift is the final aligned position error over ground-truth path
length. Rigid SE(3) errors for the same runs are released with the bundle.
""",
)

edit(
    "B1 IV-B text",
    """Table~\\ref{tab:main} lists the Sim(3) ATE RMSE of monocular ORB VO, the EKF
core, and the loop line. All numbers in the table are regenerated from the
released frames-free bundle by \\texttt{experiments/reproduce\\_kbs\\_numbers.py};
the repeat-run statistics are reported separately in
Section~\\ref{sec:exp:repeats}.
Table~\\ref{tab:main} is the main results table in TIP format. The learned descriptor and matcher comparisons appear in Tables~\\ref{tab:desc} and \\ref{tab:gates} instead of as extra rows, because they are scored on the same candidate population and are not end-to-end systems.
""",
    """Table~\\ref{tab:main} lists the Sim(3) ATE RMSE of monocular ORB VO, the EKF
core, the EKF with the depth-scale branch (EKF+scale), and the loop line. All
numbers in the table are regenerated from the released frames-free bundle by
\\texttt{experiments/reproduce\\_tip\\_numbers.py}; the repeat-run statistics are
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
)

edit(
    "B2 Table III caption and columns",
    """\\caption{Sim(3) ATE RMSE (m) on the six sequences (verified from the released
bundle; single runs). These are the only numbers in the paper produced by the full visual--inertial estimator; every other table scores an image-level decision.}
\\label{tab:main}
\\setlength{\\tabcolsep}{4pt}
\\begin{tabular}{@{}lrrrr@{}}
\\toprule
Sequence & Length (m) & VO & EKF & Loop line \\\\
\\midrule
Town05     & 485.6 & 48.26 & 44.44 & 41.14 \\\\
Town03     & 473.5 & 49.10 & 23.36 & 22.91 \\\\
Town07     & 617.9 & 50.07 & 40.64 & 39.49 \\\\
Town10HD   & 452.3 & 35.86 & 18.61 & 18.61 \\\\
KITTI07    & 692.1 & 27.84 & 22.09 & 18.45 \\\\
KITTI09    &  --   & 207.83 & 40.13 & 37.40 \\\\
\\bottomrule
\\end{tabular}
""",
    """\\caption{Sim(3) ATE RMSE (m) on the six sequences (verified from the released
bundle; single runs). EKF+scale is the core with the depth-scale branch and is
run on the four CARLA towns only; the loop line is the core plus verified loop
edges without that branch. The town rows are archived single runs and the
repeat-run estimates are in Tables~\\ref{tab:repeats} and
\\ref{tab:p2repeats}; rigid SE(3) errors are released with the bundle.}
\\label{tab:main}
\\setlength{\\tabcolsep}{3.5pt}
\\begin{tabular}{@{}lrrrrr@{}}
\\toprule
Sequence & Length (m) & VO & EKF & EKF+scale & Loop line \\\\
\\midrule
Town05     & 485.6 & 48.26 & 44.44 & 20.10 & 41.14 \\\\
Town03     & 473.5 & 49.10 & 23.36 & 16.07 & 22.91 \\\\
Town07     & 617.9 & 50.07 & 40.64 & 27.90 & 39.49 \\\\
Town10HD   & 452.3 & 35.86 & 18.61 & 14.44 & 18.61 \\\\
KITTI07    & 692.1 & 27.84 & 22.09 & --    & 18.45 \\\\
KITTI09    &  --   & 207.83 & 40.13 & --   & 37.40 \\\\
\\bottomrule
\\end{tabular}
""",
)

# ---------------------------------------------------------------------------
# IV-C patch analysis (P0-1 ref, P1-3, P1-7, P0-6, P1-13, P1-8)
# ---------------------------------------------------------------------------
edit(
    "D0 57-60 -> 56-60",
    "are moving, because $57$--$60\\%$ of the frames in these sequences sit within",
    "are moving, because $56$--$60\\%$ of the frames in these sequences sit within",
)

edit(
    "D1 same statistic population reference",
    """scored over the candidate populations of the four towns, built as in
\\S\\ref{sec:exp:loop}: frames sampled every five, resized to $518\\times392$ and
""",
    """scored over the candidate populations of the four towns, built as in
\\S\\ref{sec:exp:abl}: frames sampled every five, resized to $518\\times392$ and
""",
)

edit(
    "D2 Fig. 3 caption",
    """\\caption{Per-patch agreement separates genuine revisits from false loop
candidates.}
\\label{fig:patch}
""",
    """\\caption{Per-patch agreement separates genuine revisits from false loop
candidates. (a) Cosine similarity of the row-mean patch tokens down the $28$
patch rows for five example pairs; the residual of each pair is in the legend.
(b) Patch-by-patch agreement of two single example pairs: a true revisit
(frames $1065\\rightarrow7$, $17\\%$ of patches above $0.9$) and a false pair
($1101\\rightarrow148$, $1\\%$). Both are illustrative individuals, not the
population: over the moving-frame Town07 pairs the mean share above $0.9$ is
$48.4\\%$ for true pairs and $2.0\\%$ for false ones (\\S\\ref{sec:exp:patch}),
and the gate is calibrated on that population statistic, not on the examples.}
\\label{fig:patch}
""",
)

edit(
    "D3 ranking score paragraph",
    """As a ranking score the patch term is not a better retrieval score; it is a
same-viewpoint test. On the resampled Town07 pairs the share above $0.9$ has a
mean of $74.6\\%$ below $1$\\,m of residual and $35.3\\%$, $35.9\\%$ and $24.4\\%$ in
the $1$--$2$, $2$--$3$ and $3$--$5$\\,m bins, and no true pair beyond $1$\\,m puts
a quarter of its patches above $0.9$. Those bins hold $9$, $7$, $6$ and $17$
pairs, so the profile is quoted as a direction and not fitted. It is why the
gate can be a threshold rather than a learned score.
""",
    """As a ranking score the patch term is not a better retrieval score on the town
populations or behind the trained front ends; it is a same-viewpoint test. The
one exception among the eight profiled rows of Table~\\ref{tab:transfer} is the
frozen descriptor on KITTI~07, where its average precision is $0.409$ against
$0.323$ for the cosine, a population in which the cosine orders badly. On the
resampled Town07 pairs the share above $0.9$ has a mean of $74.6\\%$ below
$1$\\,m of residual and falls to $35.3\\%$, $35.9\\%$ and $24.4\\%$ in the
$1$--$2$, $2$--$3$ and $3$--$5$\\,m bins. Those bins hold $9$, $7$, $6$ and $17$
pairs, so the profile is quoted as a direction and not fitted. It is why the
gate can be a threshold rather than a learned score.
""",
)

edit(
    "D4 KITTI inlier-share threshold",
    """KITTI the same threshold cannot be raised, because there the inlier share of a
true pair sits below $0.30$---recall falls to $68.6\\%$, $47.6\\%$ and $47.4\\%$ at
$0.30$ and to $3.75\\%$ at $0.60$ on sequences 00, 05 and 06---so the $0.10$
constant is what keeps recall at $99\\%$, and the scale of the statistic is
front-end dependent, as \\S\\ref{sec:exp:transfer} reports for the cosine.
""",
    """KITTI the inlier share cannot carry the same $0.30$: there recall falls to
$68.6\\%$, $47.6\\%$ and $47.4\\%$ at an inlier share of $0.30$ and to $3.75\\%$,
$2.07\\%$ and $0.53\\%$ at $0.60$ on sequences 00, 05 and 06, so it is the
deployed $0.10$ that keeps recall at $99.2\\%$, $98.8\\%$ and $93.2\\%$, and the
scale of the statistic is front-end dependent, as \\S\\ref{sec:exp:transfer}
reports for the cosine.
""",
)

# ---------------------------------------------------------------------------
# IV-D learned matcher (P1-15 cites, P0-4 trio + Fig. 4 caption)
# ---------------------------------------------------------------------------
edit(
    "E1 SuperPoint/SuperGlue/USAC citations",
    """matcher would do the same job better. To answer it, SuperPoint--SuperGlue is
run over the identical candidate rows: SuperPoint is capped at $1\\,024$
keypoints (detector threshold $0.005$, NMS radius $4$), the outdoor SuperGlue
weights are used for every sequence, frames are fed as grayscale at $640$\\,px
on the long side, and a pair is scored by the number of matches that a
USAC\\_MAGSAC fundamental-matrix fit with a $1.5$\\,px threshold and $1\\,000$
iterations keeps as inliers.""",
    """matcher would do the same job better. To answer it, SuperPoint--SuperGlue
\\cite{superpoint2018,superglue2020} is
run over the identical candidate rows: SuperPoint is capped at $1\\,024$
keypoints (detector threshold $0.005$, NMS radius $4$), the outdoor SuperGlue
weights are used for every sequence, frames are fed as grayscale at $640$\\,px
on the long side, and a pair is scored by the number of matches that a
USAC\\_MAGSAC \\cite{raguram2013usac} fundamental-matrix fit with a $1.5$\\,px threshold and $1\\,000$
iterations keeps as inliers.""",
)

edit(
    "E2 shortlist trio named",
    """Over the $1\\,000$-frame sequences used here, ranking the whole gallery with
SuperGlue costs $68$\\,s per query at $67.7$\\,ms per pair, whereas the same
matcher applied to the ten candidates this front end proposes costs $0.7$\\,s,
and the shortlist retains every true edge in all three sequences
(recall@$10=1.00$; recall@$1$ is $0.18$, $0.12$ and $0.05$, so the ordering
inside the shortlist is left to the verifier). The drop-in replacement is thus
""",
    """On Town05 and Town07 ($1\\,000$ frames each, the two shortlisted town
sequences), ranking the whole gallery with SuperGlue costs $68$\\,s per query at
$67.7$\\,ms per pair, whereas the same matcher applied to the ten candidates
this front end proposes costs $0.7$\\,s, and the shortlist retains every true
edge in each of the three sequences that have one---Town05, Town07 and
KITTI~07 (recall@$10=1.00$; recall@$1$ is $0.05$, $0.18$ and $0.12$
respectively, so the ordering inside the shortlist is left to the verifier).
The drop-in replacement is thus
""",
)

edit(
    "E3 Fig. 4 caption",
    """\\caption{Rank-one accuracy of the full retrieval decision against the number of
proposals the verifier is allowed to inspect, pooled over the three sequences
with true edges ($143$ queries that have a positive in the shortlist). At one
proposal every method is the cosine top-1 by construction; the verifier's value
appears as the budget grows. SuperGlue re-ranking reaches $91.6\\%$ at ten
proposals ($0.68$\\,s per query), plain cosine stays at $65.7\\%$, and patch
agreement falls below the top-1 it started from because it reorders by
viewpoint agreement rather than by identity. The dashed line is the best any
verifier could do with the same proposals.}
""",
    """\\caption{Rank-one accuracy of the full retrieval decision against the number of
proposals the verifier is allowed to inspect, pooled over the three sequences
whose top-10 shortlist holds a positive (Town05, Town07 and KITTI~07; $143$
queries: $44$, $76$ and $23$), with the retrieval positive defined as within
$10$\\,m as in Tables~\\ref{tab:vpr} and \\ref{tab:desc}, distinct from the
$<5$\\,m loop-verification positive of \\S\\ref{sec:exp:abl}. At one proposal
every method is the cosine top-1 by construction; the verifier's value appears
as the budget grows. SuperGlue re-ranking reaches $91.6\\%$ at ten proposals
($0.68$\\,s per query), plain cosine stays at $65.7\\%$, and patch agreement falls
below the top-1 it started from because it reorders by viewpoint agreement
rather than by identity. The dashed line is the best any verifier could do with
the same proposals.}
""",
)

# ---------------------------------------------------------------------------
# IV-E KITTI protocol: spell out the 10 m retrieval positive (P0-4)
# ---------------------------------------------------------------------------
edit(
    "F1 IV-E protocol",
    """$50$\\,m back along the ground-truth path and within $10$\\,m of it, and the
frozen DINOv2-S descriptor is used exactly as in
Section~\\ref{sec:exp:patch}. No parameter is retuned for this benchmark.
""",
    """$50$\\,m back along the ground-truth path, and a retrieved frame counts as a
hit when it lies within $10$\\,m of the query along the ground-truth trajectory.
This $10$\\,m retrieval positive is the protocol of this subsection and of
Tables~\\ref{tab:kitti}--\\ref{tab:matcher_swap}, distinct from the $<5$\\,m
loop-verification positive of \\S\\ref{sec:exp:abl}. The frozen DINOv2-S
descriptor is used exactly as in Section~\\ref{sec:exp:patch}. No parameter is
retuned for this benchmark.
""",
)

edit(
    "F2 Table IV caption 10 m positive",
    """\\caption{KITTI odometry, image-only. Recall is over the $50$\\,m arc prefix;
average precision is over the top-$20$ candidate population of the same
""",
    """\\caption{KITTI odometry, image-only, with the $10$\\,m retrieval positive.
Recall is over the $50$\\,m arc prefix;
average precision is over the top-$20$ candidate population of the same
""",
)

edit(
    "E4 LightGlue citation",
    """about verification or a statement about SuperGlue. LightGlue replaces it on the
same shortlist, behind the same SuperPoint detector at the same resolution, and
""",
    """about verification or a statement about SuperGlue. LightGlue \\cite{lightglue2023}
replaces it on the same shortlist, behind the same SuperPoint detector at the
same resolution, and
""",
)

# ---------------------------------------------------------------------------
# IV-K Table XIII prose: R@5 numbers not in the table (P1-11)
# ---------------------------------------------------------------------------
edit(
    "K1 descriptors prose without R@5",
    """same-view revisits both do: Town07 reaches $93.4/97.4/98.7$ (EigenPlaces) and
$67.1/96.0/96.0$ (CosPlace) against $63.2/72.4/90.8$ for the frozen descriptor,
KITTI~07 reaches $100\\%$ at $N=1$ for both against $62.5\\%$, and KITTI~09
saturates for all three. Town03 reverses: six queries, CosPlace $33.3\\%$
R@1, EigenPlaces $0.0\\%$, frozen $0.0\\%$---too few queries to read as anything
but a spread.
""",
    """same-view revisits both do: Town07 reaches $93.4\\%$ at rank one and $98.7\\%$
at rank ten (EigenPlaces) and $67.1\\%$ / $96.0\\%$ (CosPlace) against $63.2\\%$ /
$90.8\\%$ for the frozen descriptor, KITTI~07 reaches $100\\%$ at $N=1$ for both
against $62.5\\%$, and KITTI~09 saturates for all three. Town03 reverses: six
queries, CosPlace $33.3\\%$ R@1, EigenPlaces $0.0\\%$, frozen $0.0\\%$---too few
queries to read as anything but a spread.
""",
)

# ---------------------------------------------------------------------------
# IV-L transfer: AP sentence (P1-12) and Table XIV caption (P0-5)
# ---------------------------------------------------------------------------
edit(
    "L1 cosine AP sentence",
    """candidates it never proposed, because it is computed from DINOv2 tokens on both
sides and never looks at the retriever's score. The cosine does not transport:
inside the EigenPlaces population its own AP is $0.956$, the best of the three,
and the values still sit on a different scale.
""",
    """candidates it never proposed, because it is computed from DINOv2 tokens on both
sides and never looks at the retriever's score. The cosine is not portable in
the same sense: its own average precision is $0.949$, $0.985$ and $0.956$ on
Town07 and $0.323$, $0.652$ and $0.667$ on KITTI~07 under the frozen, CosPlace
and EigenPlaces populations, and its scores sit on a different scale in each,
so a fixed threshold is calibrated to the retriever rather than to the pair.
""",
)

edit(
    "L2 Table XIV caption",
    """\\caption{The same verifier on three candidate populations: the top-10 shortlist
scored by the frozen DINOv2-S, by CosPlace or by EigenPlaces, identical protocol on
the moving-frame draw of \\S\\ref{sec:exp:abl}, $4\\,616$--$5\\,759$ pairs per town row
and $2\\,099$--$2\\,121$ for KITTI~07. AP is within-population; P/R are at the
deployed $0.94$ and at $0.90$ combined with agreement $\\ge0.20$. Town05 has no true
edge at $<5$\\,m under the frozen descriptor, so its R@10 and AP are dashes.}
""",
    """\\caption{The same verifier on three candidate populations: each row scores the
top-10 shortlist of the frozen DINOv2-S, CosPlace or EigenPlaces on the
moving-frame draw of \\S\\ref{sec:exp:abl}. Row pair counts are shortlist pairs
(at most $10N_q$: $4\\,616$--$5\\,759$ for the Town05 and Town07 rows at $597$
and $512$ queries, $2\\,099$--$2\\,121$ for KITTI~07 at $215$ queries), not the
$2\\,784$--$2\\,819$ candidate pairs per town of \\S\\ref{sec:exp:abl}. AP is
within-population; P/R are at the deployed $0.94$ and at $0.90$ combined with
agreement $\\ge0.20$. Town05 has no true edge at $<5$\\,m under the frozen
descriptor, so its R@10 and AP are dashes.}
""",
)

# ---------------------------------------------------------------------------
# IV-N ablation section (P0-7, P0-1, P0-6, P1-9, P1-10, P0-4, P1-6)
# ---------------------------------------------------------------------------
edit(
    "N1 KBS snapshot",
    """than of the protocol---the 128-d head of the KBS snapshot, fitted on these very
sequences, scores $98.4\\%$ and $48.1\\%$ R@1 on the same queries (in-sample,
""",
    """than of the protocol---an earlier 128-d scale head, fitted on these very
sequences, scores $98.4\\%$ and $48.1\\%$ R@1 on the same queries (in-sample,
""",
)

edit(
    "N2 KBS runs wording",
    """one the KBS runs were produced with, and changing it would invalidate the
trajectory numbers; the ablation marks the pooling rule as a free parameter to
""",
    """one the reported runs were produced with, and changing it would invalidate the
trajectory numbers; the ablation marks the pooling rule as a free parameter to
""",
)

edit(
    "N3 Town07 patch precision/recall",
    """($0.67$--$0.78$) for the true ones. Patch agreement at $0.30$ reads $58.97\\%$
precision and $58.97\\%$ recall there. The $4.45\\%$ this population reported
""",
    """($0.67$--$0.78$) for the true ones. Patch agreement at $0.30$ reads $100.00\\%$
precision at $58.97\\%$ recall there ($23$ pairs, every one of them a true
revisit). The $4.45\\%$ this population reported
""",
)

edit(
    "N4 KITTI cost of 0.30 and dense-draw towns",
    """Town07 it accepts no true pair the geometric gate rejects and drops $16$ that
the gate keeps, and on KITTI it costs $610$ true edges. Saturation is also
local, not a property of a sequence---on the index-sampled draw, at the densest
revisit region of each town, the same gate reads $86.05\\%$, $27.07\\%$ and
$3.16\\%$---so the monitor has to run over a window. Neither verifier repairs Town05, and in the saturated regime
one accepted pair in forty on Town03 is a true revisit.
""",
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
)

edit(
    "N5 Table XVII paragraph",
    """Table~\\ref{tab:gates} states the same result at one operating point for every
sequence, all labels recomputed under the single definition used here ($<5$\\,m,
heading under $60^{\\circ}$, $5$--$20$\\,m excluded). It supersedes the two earlier
tables in this section, which were built on inherited label columns and on a
$<10$\\,m definition of a true edge: those labels disagree with ground truth on
every sequence they cover, by $50$ edges on Town05, $221$ on Town03, $171$ on
Town07 and $80$ on KITTI~07, so the ranking and precision figures computed from
them are withdrawn rather than renumbered. Recomputing them under the definition
here is the next revision, not a correction to this one.
""",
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
)

edit(
    "N6 Table XVII caption + Town07 row",
    """\\caption{The two verifiers at one operating point, every sequence relabelled
under the definition of \\S\\ref{sec:exp:abl}. Geometry is the inlier gate
(1.0\\,px, at least 10 inliers and an inlier share of $0.10$); patch is the share
of the 1036 patch pairs with cosine above $0.9$, thresholded at $0.30$. Candidates for the towns come from moving frames only (\\S\\ref{sec:exp:abl}), and the true-edge column counts the positives in
each population. Cells are precision / recall in percent; the patch column is left empty where the gate is
not needed because the acceptance rate stays below the saturation trigger.}
\\label{tab:gates}
\\setlength{\\tabcolsep}{5pt}
\\begin{tabular}{@{}lrcc@{}}
\\toprule
Sequence & True edges & Geometry & Saturated, with patch \\\\
\\midrule
KITTI 00 & 774 & 100.00 / 99.22 & -- \\\\
KITTI 05 & 338 & 100.00 / 98.82 & -- \\\\
KITTI 06 & 190 & 96.20 / 93.16 & -- \\\\
Town03 & 42 & 2.38 / 100.00 & 26.92 / 83.33 \\\\
Town05 & 35 & 2.43 / 100.00 & 35.80 / 82.86 \\\\
Town10HD & 38 & 1.45 / 100.00 & 80.00 / 63.16 \\\\
Town07 & 39 & 1.82 / 100.00 & 58.97 / 58.97 \\\\
\\bottomrule
\\end{tabular}
""",
    """\\caption{The two verifiers at one operating point, every sequence relabelled
under the loop-verification definition of \\S\\ref{sec:exp:patch} ($<5$\\,m,
heading under $60^{\\circ}$, $5$--$20$\\,m excluded). Geometry is the inlier gate
(1.0\\,px, at least 10 inliers and an inlier share of $0.10$); patch is the share
of the 1036 patch pairs with cosine above $0.9$, thresholded at $0.30$. Candidates for the towns come from moving frames only (\\S\\ref{sec:exp:abl}), and the true-edge column counts the positives in
each population. Cells are precision / recall in percent; the patch column is left empty where the gate is
not needed because the acceptance rate stays below the saturation trigger.
KITTI~07 is omitted as in-sample (see the limit in \\S\\ref{sec:discussion}).}
\\label{tab:gates}
\\setlength{\\tabcolsep}{5pt}
\\begin{tabular}{@{}lrcc@{}}
\\toprule
Sequence & True edges & Geometry & Saturated, with patch \\\\
\\midrule
KITTI 00 & 774 & 100.00 / 99.22 & -- \\\\
KITTI 05 & 338 & 100.00 / 98.82 & -- \\\\
KITTI 06 & 190 & 96.20 / 93.16 & -- \\\\
Town03 & 42 & 2.38 / 100.00 & 26.92 / 83.33 \\\\
Town05 & 35 & 2.43 / 100.00 & 35.80 / 82.86 \\\\
Town10HD & 38 & 1.45 / 100.00 & 80.00 / 63.16 \\\\
Town07 & 39 & 1.82 / 100.00 & 100.00 / 58.97 \\\\
\\bottomrule
\\end{tabular}
""",
)

# ---------------------------------------------------------------------------
# Discussion and conclusion (P0-7, P1-5, P0-1, Town07 precision)
# ---------------------------------------------------------------------------
edit(
    "V1 KBS scale numbers",
    "VO and EKF rows only, and the KBS scale numbers are not repeated as results.",
    "VO and EKF rows only, and the depth-scale numbers are not repeated as results.",
)

edit(
    "V2 KITTI 07 6.1% clause",
    """another lane; on KITTI~07 a $0.10$ threshold cuts recall to $6.1\\%$
(\\S\\ref{sec:exp:patch}). It is a confirmation test, not a retrieval method.
""",
    """another lane; on KITTI~07 agreement at $0.20$ behind a $0.90$ cosine recovers
$100\\%$ precision at $11.1$--$12.5\\%$ recall (Table~\\ref{tab:transfer}). It is
a confirmation test, not a retrieval method.
""",
)

edit(
    "X1 conclusion gate list",
    """proposes, and a per-patch agreement statistic decides, inside a gate set of
persistence, orientation, arc separation and correction budget. On the $11\\,213$ town pairs assembled here the agreement score is a
usable second stage
rather than a better retrieval score---$58.97\\%$ precision at $58.97\\%$ recall on
the relabelled Town07 population, at the operating point where the geometric gate
has saturated---for $0.40$\\,MMAC per candidate, $1$--$2\\%$ of the
""",
    """proposes, and a per-patch agreement statistic decides, inside a gate set of
descriptor similarity, persistence, orientation, frame and arc separation,
correction budget, ORB geometry and patch agreement. On the $11\\,213$ town pairs assembled here the agreement score is a
usable second stage
rather than a better retrieval score---$100.00\\%$ precision at $58.97\\%$ recall on
the relabelled Town07 population, at the operating point where the geometric gate
has saturated---for $0.40$\\,MMAC per candidate, $1$--$2\\%$ of the
""",
)

# ---------------------------------------------------------------------------
# New references (P1-15)
# ---------------------------------------------------------------------------
BIB_ADD = r"""
@inproceedings{superpoint2018,
  author    = {DeTone, Daniel and Malisiewicz, Tomasz and Rabinovich, Andrew},
  title     = {{SuperPoint}: Self-Supervised Interest Point Detection and Description},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops},
  pages     = {224--236},
  year      = {2018}
}

@inproceedings{superglue2020,
  author    = {Sarlin, Paul-Edouard and DeTone, Daniel and Malisiewicz, Tomasz and Rabinovich, Andrew},
  title     = {{SuperGlue}: Learning Feature Matching with Graph Neural Networks},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages     = {4938--4947},
  year      = {2020}
}

@inproceedings{lightglue2023,
  author    = {Lindenberger, Philipp and Sarlin, Paul-Edouard and Pollefeys, Marc},
  title     = {{LightGlue}: Local Feature Matching at Light Speed},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages     = {17627--17638},
  year      = {2023}
}

@article{raguram2013usac,
  author  = {Raguram, Rahul and Chum, Ond{\v{r}}ej and Pollefeys, Marc and Matas, Ji{\v{r}}{\'i} and Frahm, Jan-Michael},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  title   = {{USAC}: A Universal Framework for Random Sample Consensus},
  year    = {2013},
  volume  = {35},
  number  = {8},
  pages   = {2022--2038},
  doi     = {10.1109/TPAMI.2012.257}
}

@article{welch1967,
  author  = {Welch, Peter D.},
  journal = {IEEE Transactions on Audio and Electroacoustics},
  title   = {The Use of Fast {Fourier} Transform for the Estimation of Power Spectra: A Method Based on Time Averaging over Short, Modified Periodograms},
  year    = {1967},
  volume  = {15},
  number  = {2},
  pages   = {70--73},
  doi     = {10.1109/TAU.1967.1161901}
}
"""


def main() -> int:
    src = TEX.read_text(encoding="utf-8")
    for tag, old, new in EDITS:
        n = src.count(old)
        assert n == 1, f"{tag}: expected 1 occurrence, found {n}"
        src = src.replace(old, new)
    TEX.write_text(src, encoding="utf-8")
    print(f"applied {len(EDITS)} tex edits")

    bib = REPO / "paper" / "refs.bib"
    body = bib.read_text(encoding="utf-8")
    missing = []
    for key in ("superpoint2018", "superglue2020", "lightglue2023",
                "raguram2013usac", "welch1967"):
        if "{" + key + "," not in body:
            missing.append(key)
    assert missing == ["superpoint2018", "superglue2020", "lightglue2023",
                       "raguram2013usac", "welch1967"], missing
    body = body.rstrip() + "\n" + BIB_ADD
    bib.write_text(body, encoding="utf-8")
    print("appended 5 bib entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
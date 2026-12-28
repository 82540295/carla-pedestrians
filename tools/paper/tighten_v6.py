#!/usr/bin/env python3
"""Tighten the v6 revisions back to 15 pages without dropping any review item."""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEX = os.path.join(ROOT, "paper", "bilm_tip.tex")
BIB = os.path.join(ROOT, "paper", "refs.bib")


def sub(text: str, old: str, new: str, tag: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"[{tag}] expected 1 occurrence, found {n}:\n{old[:200]}")
    return text.replace(old, new)


def main() -> int:
    t = open(TEX, encoding="utf-8").read()
    bib = open(BIB, encoding="utf-8").read()

    # Abstract: digest the Town10HD clause
    t = sub(
        t,
        "odometry $00/05/06$; on fixed-start town routes the repeats show no established\n"
        "margin over the scale-corrected EKF on Town05 ($p=0.78$) or Town03 ($p=0.44$),\n"
        "while on Town10HD the full system is lower in all four repeats ($p=0.0625$). An\n"
        "untuned gate lowers held-out KITTI~09 shape error by 6.8\\%, and an",
        "odometry $00/05/06$; on fixed-start town routes the repeats show no established\n"
        "margin over the scale-corrected EKF (Town05 $p=0.78$, Town03 $p=0.44$; Town10HD\n"
        "lower in all four, $p=0.0625$). An untuned gate lowers held-out KITTI~09 shape\n"
        "error by 6.8\\%, and an",
        "abstract P0-2",
    )

    # Intro remark: compress
    t = sub(
        t,
        "A remark on where the novelty sits, stated once here and used throughout. The\n"
        "system is organised the way the task is performed rather than the way it is usually\n"
        "decomposed: a place first feels familiar, and only a second, costlier step decides\n"
        "whether that feeling is allowed to change the map. Section~\\ref{sec:method:verify}\n"
        "makes the two steps separate objects, Section~\\ref{sec:exp:loop} switches the second\n"
        "one off on purpose and reports what that costs, and Section~\\ref{sec:discussion} names the one step a\n"
        "person can take and this implementation cannot. Everything else in the paper --- the\n"
        "filter, the map, the retrieval --- exists to give that distinction something to act\n"
        "on.",
        "The system is organised the way the task is performed: a place first feels\n"
        "familiar, and only a second, costlier step decides whether that feeling may\n"
        "change the map. Section~\\ref{sec:method:verify} makes the two steps separate\n"
        "objects, Section~\\ref{sec:exp:loop} switches the second off, and\n"
        "Section~\\ref{sec:discussion} names the one step a person can take and this\n"
        "implementation cannot.",
        "intro remark",
    )

    # Contribution 3: name only systems that are cited
    t = sub(
        t,
        "and not against ORB-SLAM3, VINS-Fusion or OpenVINS.",
        "and not against ORB-SLAM2, VINS-Mono or VINS-Fusion.",
        "contrib 3 systems",
    )

    # II-C: cite the systems that are actually named (ORB-SLAM2 = MurArtal2017)
    t = sub(
        t,
        "Tightly coupled VIO (VINS-Mono/Fusion, ORB-SLAM3, OpenVINS)\n"
        "\\cite{Qin2018,VinsFusion2018,Campos2021,Geneva2020} fuses visual and inertial factors in a",
        "Tightly coupled VIO (VINS-Mono/Fusion, ORB-SLAM2)\n"
        "\\cite{Qin2018,VinsFusion2018,MurArtal2017} fuses visual and inertial factors in a",
        "II-C citation",
    )
    import re
    for key in ("Campos2021", "Geneva2020"):
        bib, n = re.subn(r"\n@\w+\{" + key + r",.*?\n\}\n", "\n", bib, flags=re.S)
        if n != 1:
            raise SystemExit(f"bib entry {key}: expected 1, found {n}")
    bib = re.sub(r"\n{3,}(?=@|$)", "\n\n", bib)

    # IV-B: tighter, still precise about repeats and Full
    t = sub(
        t,
        "full system. All numbers in the table are single archived runs, regenerated\n"
        "from the released frames-free bundle by\n"
        "\\texttt{experiments/reproduce\\_tip\\_numbers.py}; repeat-run estimates are in\n"
        "Section~\\ref{sec:exp:repeats} and not in this table.",
        "full system. All numbers are single archived runs, regenerated from the\n"
        "released frames-free bundle by\n"
        "\\texttt{experiments/reproduce\\_tip\\_numbers.py}; repeat estimates are in\n"
        "Section~\\ref{sec:exp:repeats}.",
        "IV-B opening",
    )
    t = sub(
        t,
        "CARLA-trained head and is not run on KITTI, where the full system is the loop\n"
        "line ($18.45$ and $37.40$\\,m). On the towns the full system adds the verified\n"
        "loops to EKF+scale: $18.07$, $15.31$, $28.75$ and $14.44$\\,m. Of the repeat\n"
        "sets only Town05 carries a full-system row with the unscaled core beside it\n"
        "(Table~\\ref{tab:repeats}); Table~\\ref{tab:p2repeats} repeats EKF+scale and\n"
        "the full system (loop line, re-anchoring off) on Town03 and Town10HD, and\n"
        "does not re-run the unscaled core.",
        "CARLA-trained scale branch is not run on KITTI, where the full system equals\n"
        "the loop line ($18.45$ and $37.40$\\,m); on the towns the full system is\n"
        "EKF+scale plus verified loops ($18.07$, $15.31$, $28.75$, $14.44$\\,m). Only\n"
        "Town05 repeats a full-system row beside the unscaled core\n"
        "(Table~\\ref{tab:repeats}); Table~\\ref{tab:p2repeats} repeats EKF+scale and\n"
        "the full system (S2off) on Town03 and Town10HD, without an unscaled core.",
        "IV-B scale/Full",
    )
    t = sub(
        t,
        "\\caption{Sim(3) ATE RMSE (m) on the six sequences (archived single runs).\n"
        "EKF+scale is the core with the depth-scale branch (CARLA towns only); the loop\n"
        "line is the core plus verified loops, without that branch; Full is EKF+scale\n"
        "plus verified loops (on KITTI, where the scale branch is not run, Full equals\n"
        "the loop line). Repeat estimates, which differ from these single runs, are in\n"
        "Tables~\\ref{tab:repeats} and \\ref{tab:p2repeats}.}",
        "\\caption{Sim(3) ATE RMSE (m) on six sequences (archived single runs; repeat\n"
        "estimates differ and are in Tables~\\ref{tab:repeats} and \\ref{tab:p2repeats}).\n"
        "EKF+scale: core with depth-scale branch (towns only); loop line: core plus\n"
        "verified loops without it; Full: EKF+scale plus verified loops (equals the loop\n"
        "line on KITTI).}",
        "Table III caption",
    )

    # IV-D: tighter label sentence, SuperGlue paragraph
    t = sub(
        t,
        "No candidate is re-mined: every row is one of the candidate pairs scored for\n"
        "Fig.~\\ref{fig:cascade}, with the same label. That label is a $10$\\,m retrieval\n"
        "positive --- top-10 candidates per stride-$5$ frame at arc separation at least\n"
        "$50$\\,m and heading difference at most $60^\\circ$, positive when ground-truth\n"
        "positions lie within $10$\\,m --- not the $<5$\\,m loop-verification positive of\n"
        "Table~\\ref{tab:gates}; KITTI~07 appears here although Table~\\ref{tab:gates}\n"
        "omits it as in-sample.",
        "No candidate is re-mined: every row is one of the candidate pairs scored for\n"
        "Fig.~\\ref{fig:cascade}, with the same $10$\\,m retrieval label---top-10 stride-5\n"
        "candidates at arc separation $\\ge50$\\,m and heading difference $\\le60^\\circ$,\n"
        "positive within $10$\\,m of ground truth---not the $<5$\\,m loop-verification\n"
        "label of Table~\\ref{tab:gates}; KITTI~07 appears here although\n"
        "Table~\\ref{tab:gates} omits it as in-sample.",
        "IV-D label",
    )
    t = sub(
        t,
        "SuperGlue is the better ranker, and on the two sequences where the front end\n"
        "ranks badly it is not close: $0.921$ against $0.241$ on KITTI~07 and $0.097$\n"
        "against $0.008$ on Town05, while on Town07, where the descriptor already works,\n"
        "the gain is marginal ($0.931$ against $0.909$) and the inlier ratio is a worse\n"
        "score than plain cosine ($0.649$). Read with Table~\\ref{tab:gates} this\n"
        "settles what the gate is for. It is not a verification rule that competes with\n"
        "a matcher; it is a front end cheap enough to score every frame in the gallery.\n"
        "On Town05 and Town07 ($1\\,000$ frames each, the two shortlisted town\n"
        "sequences), ranking the whole gallery with SuperGlue costs $68$\\,s per query at\n"
        "$67.7$\\,ms per pair, whereas the same matcher applied to the ten candidates\n"
        "this front end proposes costs $0.7$\\,s, and the shortlist retains every $10$\\,m\n"
        "retrieval positive in each of the three sequences that have one---Town05,\n"
        "Town07 and KITTI~07 (recall@$10=1.00$; recall@$1$, the fraction of queries with\n"
        "a positive whose top-ranked entry is one, is $0.05$, $0.18$ and $0.12$, so the\n"
        "ordering inside the shortlist is left to the verifier).\n"
        "The drop-in replacement is thus\n"
        "one line of configuration, and the reported trajectory and sequence-level\n"
        "numbers are a floor for a system that spends $10$\\,ms of GPU time per query\n"
        "rather than $68$\\,s.",
        "SuperGlue is the better ranker, and where the front end ranks badly it is not\n"
        "close: $0.921$ against $0.241$ on KITTI~07 and $0.097$ against $0.008$ on\n"
        "Town05; on Town07 the gain is marginal ($0.931$ against $0.909$; inlier ratio\n"
        "$0.649$, worse than cosine). Read with Table~\\ref{tab:gates}, this settles what\n"
        "the gate is for: not a verification rule competing with a matcher, but a front\n"
        "end cheap enough to score the gallery. On the two shortlisted town sequences\n"
        "($1\\,000$ frames), ranking the gallery with SuperGlue costs $68$\\,s per query\n"
        "at $67.7$\\,ms per pair, against $0.7$\\,s on the ten proposals, and the\n"
        "shortlist retains every $10$\\,m retrieval positive in each of the three\n"
        "sequences that have one---Town05, Town07 and KITTI~07 (recall@$10=1.00$;\n"
        "recall@$1$, the share of positive-bearing queries whose top entry is a\n"
        "positive, is $0.05$, $0.18$, $0.12$, so ordering inside the shortlist is left\n"
        "to the verifier). The drop-in replacement is one line of configuration; the\n"
        "reported trajectory numbers are a floor for a system spending $10$\\,ms per\n"
        "query rather than $68$\\,s.",
        "SuperGlue paragraph",
    )

    # P2-2 Fig. 4 caption: keep provenance, cut length
    t = sub(
        t,
        "$44$, $76$, $23$). The queries are strided-$5$ frames whose top-10 shortlist\n"
        "contains a $10$\\,m retrieval positive ($44$ of $1\\,000$ Town05, $76$ of\n"
        "$1\\,000$ Town07, $23$ of $221$ KITTI~07 samples); candidates may lie before or\n"
        "after the query ($\\ge50$\\,m arc, heading within $60^\\circ$), so this is a\n"
        "bidirectional shortlist query set, not the past-only set of\n"
        "Table~\\ref{tab:desc} ($25$, $76$, $16$) or the all-frame Table~\\ref{tab:vpr}.\n"
        "The positive is $10$\\,m, distinct from the $<5$\\,m loop-verification positive\n"
        "of \\S\\ref{sec:exp:abl}. At one proposal",
        "$44$, $76$, $23$). The queries are stride-5 frames whose top-10 bidirectional\n"
        "shortlist (arc $\\ge50$\\,m, heading $\\le60^\\circ$) holds a $10$\\,m positive\n"
        "($44/1\\,000$, $76/1\\,000$, $23/221$ samples), not the past-only query sets of\n"
        "Table~\\ref{tab:vpr} (all frames: $127$, $382$, $78$) or Table~\\ref{tab:desc}\n"
        "(stride 5: $25$, $76$, $16$); the positive is $10$\\,m, distinct from the\n"
        "$<5$\\,m loop-verification positive of \\S\\ref{sec:exp:abl}. At one proposal",
        "Fig4 caption",
    )

    # IV-E paragraph tighten
    t = sub(
        t,
        "The verifier, in contrast, is nearly indifferent to who proposes the pairs: its\n"
        "average precision moves by $0.010$, $0.031$ and $0.044$ across the three front\n"
        "ends on 00, 05 and 06, while the average precision of the front ends' own\n"
        "cosine moves by $0.117$, $0.060$ and $0.254$. Two conclusions follow, and they\n"
        "are the ones the architecture was built on. The patch term is not a better\n"
        "ranker than a trained front end --- on 00 it sits at $0.571$ against CosPlace's\n"
        "$0.798$ --- so it must not be sold as one; what it offers is an ordering that\n"
        "does not have to be learned, that does not collapse when the front end changes,\n"
        "and that can be priced per query. And a cascade calibrated on one front end\n"
        "does not transfer: the $0.90$ floor that yields $0.565$ on the DINOv2 shortlist\n"
        "of 00 collapses to $0.221$ on the CosPlace shortlist of 06, where CosPlace's\n"
        "scores are compressed. The floor is a calibration constant, the agreement is\n"
        "the mechanism.",
        "The verifier is nearly indifferent to who proposes the pairs: its average\n"
        "precision moves by $0.010$, $0.031$ and $0.044$ across the three front ends,\n"
        "while their own cosine moves by $0.117$, $0.060$ and $0.254$. The patch term is\n"
        "not a better ranker than a trained front end --- on 00 it sits at $0.571$\n"
        "against CosPlace's $0.798$ --- so it must not be sold as one; it offers an\n"
        "ordering that need not be learned, does not collapse when the front end\n"
        "changes, and can be priced per query. A cascade calibrated on one front end\n"
        "also does not transfer: the $0.90$ floor yielding $0.565$ on the DINOv2\n"
        "shortlist of 00 collapses to $0.221$ on the CosPlace shortlist of 06, where\n"
        "CosPlace's scores are compressed. The floor is a calibration constant, the\n"
        "agreement is the mechanism.",
        "IV-E frontends paragraph",
    )
    t = sub(
        t,
        "Fig.~\\ref{fig:cascade_frontends} redraws the budget curve with CosPlace proposing\n"
        "the candidates and SuperGlue doing the verification. The ceiling is unchanged\n"
        "--- $98.6\\%$ at twenty pairs, which is what the verifier can recover when it is\n"
        "given everything --- but the entry point moves from $94.5\\%$ to $96.4\\%$, and\n"
        "the verifier is therefore worth $2.2$ points instead of $4.1$. The practical\n"
        "consequence is sharp: one verified pair drawn from the CosPlace shortlist is\n"
        "better than ten drawn from the DINOv2 shortlist ($96.4$ against $96.2$), so a\n"
        "stronger front end does not make verification unnecessary, it moves the budget\n"
        "two orders of magnitude to the left. The patch term behaves differently and the\n"
        "figure does not hide it: applied to the CosPlace shortlist it falls from $96.4\\%$\n"
        "to $93.0\\%$ as the budget grows, because re-ranking a shortlist that already\n"
        "contains the right place by viewpoint agreement is the failure mode\n"
        "identified in Section~\\ref{sec:exp:sg} rather than a service.",
        "Fig.~\\ref{fig:cascade_frontends} redraws the budget curve with CosPlace\n"
        "proposing and SuperGlue verifying. The ceiling is unchanged ($98.6\\%$ at\n"
        "twenty pairs), but the entry point moves from $94.5\\%$ to $96.4\\%$, so the\n"
        "verifier is worth $2.2$ points instead of $4.1$: one verified pair from the\n"
        "CosPlace shortlist beats ten from the DINOv2 shortlist ($96.4$ against $96.2$).\n"
        "A stronger front end does not make verification unnecessary; it moves the\n"
        "budget two orders of magnitude left. Applied to the CosPlace shortlist the\n"
        "patch term falls from $96.4\\%$ to $93.0\\%$ as the budget grows, because\n"
        "re-ranking a shortlist already containing the right place by viewpoint\n"
        "agreement is the failure mode of Section~\\ref{sec:exp:sg}.",
        "Fig5 paragraph",
    )

    # IV-F P0-1 paragraph tighten
    t = sub(
        t,
        "sits on the other population. Of the 871, 375 and 204 true revisits that pass\n"
        "this $0.90$ descriptor gate, the same threshold keeps 162, 66 and 72 --- $18.6$,\n"
        "$17.6$ and $35.3$ percent, the 300 constraints of\n"
        "Table~\\ref{tab:constraint_prec}. These denominators are not those of\n"
        "Table~\\ref{tab:gates}, which scores the subset of candidate pairs above the\n"
        "deployed $0.94$ similarity gate: on that subset the same labels give 774, 338\n"
        "and 190 true edges and the identical 300 accepted pairs read $20.9$, $19.5$ and\n"
        "$37.9$ percent. The difference is the descriptor gate, not the labels or the\n"
        "patch threshold. A descriptor\n"
        "alone is not wrong about these pairs in the sense of ranking them first; it simply\n"
        "cannot refuse them at a threshold that keeps the revisits. That is the whole job of\n"
        "the second stage, and it is why the comparison in Table~\\ref{tab:loop_closure} moves\n"
        "by a factor of seven to twenty-seven rather than by a few percent.",
        "sits on the other population. Of the 871, 375 and 204 true revisits above this\n"
        "$0.90$ gate, the same threshold keeps 162, 66 and 72 --- $18.6$, $17.6$ and\n"
        "$35.3$ percent, the 300 constraints of Table~\\ref{tab:constraint_prec}.\n"
        "Table~\\ref{tab:gates} instead scores the subset above the deployed $0.94$\n"
        "similarity gate: there the same labels give 774, 338 and 190 true edges, and\n"
        "the same 300 accepted pairs read $20.9$, $19.5$ and $37.9$ percent. The\n"
        "difference is the gate, not the labels. That is the whole job of the second\n"
        "stage, and it is why Table~\\ref{tab:loop_closure} moves by a factor of seven to\n"
        "twenty-seven rather than by a few percent.",
        "IV-F P0-1 paragraph",
    )
    t = sub(
        t,
        "\\caption{The two populations the gate has to separate, on the KITTI odometry pairs of\n"
        "Section~\\ref{sec:exp:loop}, both already above the $0.90$ descriptor gate. Grey:\n"
        "pairs more than twenty metres apart, look-alikes that are not the same place. Red:\n"
        "true revisits, within five metres and sixty degrees. The dashed line is the deployed\n"
        "patch-agreement threshold of $0.30$. Every grey pair lies to its left (the largest\n"
        "value among the $17\\,791$ is $0.274$); the red population straddles it, and the\n"
        "threshold keeps $162$, $66$ and $72$ of the $871$, $375$ and $204$ revisits above\n"
        "this $0.90$ gate (at the $0.94$ similarity gate of Table~\\ref{tab:gates} the\n"
        "same $300$ pairs are kept out of $774$, $338$ and $190$).}",
        "\\caption{The two populations the gate has to separate, on the KITTI odometry\n"
        "pairs of Section~\\ref{sec:exp:loop}, all above the $0.90$ descriptor gate.\n"
        "Grey: pairs more than twenty metres apart; red: true revisits within five metres\n"
        "and sixty degrees. The dashed line is the $0.30$ patch-agreement threshold.\n"
        "Every grey pair lies left of it (max $0.274$ of $17\\,791$); the threshold keeps\n"
        "$162$, $66$ and $72$ of the $871$, $375$ and $204$ revisits above this $0.90$\n"
        "gate (at the $0.94$ gate of Table~\\ref{tab:gates}: $300$ of $774$, $338$,\n"
        "$190$).}",
        "Fig6 caption",
    )

    # IV-M P0-2 paragraph + Table XVI caption tighten
    t = sub(
        t,
        "The third set re-runs the Town03 and Town10HD fixed-start routes with four\n"
        "traffic seeds each (seeds 1--4, 5\\,000 frames, 20 vehicles and 20 pedestrians).\n"
        "All eight runs were replayed with the depth-scale head active, so the EKF row\n"
        "of Table~\\ref{tab:p2repeats} is the scale-corrected EKF (EKF+scale in\n"
        "Table~\\ref{tab:main}) and the loop line with re-anchoring off is the full\n"
        "system; the unscaled core was not replayed in this batch and is not listed.\n"
        "On Town10HD the full system is below EKF+scale in all four repeats,\n"
        "$-0.80\\pm0.52$\\,m ($p=0.0625$, the smallest attainable for $n=4$); on Town03\n"
        "it is not, $+0.38\\pm1.65$\\,m, better in 3 of 4 ($p=0.44$). With four repeats no\n"
        "test can fall below $0.0625$, so this set is reported as spread and direction\n"
        "rather than as significance, and read together with the Town05 result it\n"
        "locates the full system's margin over EKF+scale on the fixed-start routes as\n"
        "small and town-dependent. Both towns reproduce the EKF+scale-over-VO margin\n"
        "in all four repeats ($p=0.0625$).",
        "The third set re-runs Town03 and Town10HD fixed-start routes (four seeds each,\n"
        "5\\,000 frames, 20 vehicles and 20 pedestrians). All eight runs were replayed\n"
        "with the depth-scale head active, so the EKF row of Table~\\ref{tab:p2repeats}\n"
        "is the scale-corrected EKF (EKF+scale in Table~\\ref{tab:main}) and the loop\n"
        "line with re-anchoring off is the full system; the unscaled core was not\n"
        "replayed and is not listed. On Town10HD the full system is below EKF+scale in\n"
        "all four repeats, $-0.80\\pm0.52$\\,m ($p=0.0625$, the smallest attainable for\n"
        "$n=4$); on Town03 it is not, $+0.38\\pm1.65$\\,m, better in 3 of 4 ($p=0.44$).\n"
        "With four repeats no test falls below $0.0625$, so this set reports spread and\n"
        "direction: the full system's margin over EKF+scale is small and town-dependent,\n"
        "as on Town05; both towns reproduce the EKF+scale-over-VO margin in all four\n"
        "repeats ($p=0.0625$).",
        "IV-M P0-2",
    )
    t = sub(
        t,
        "\\caption{Second fixed-start repeat set: Town03 and Town10HD, 4 traffic seeds\n"
        "each (seeds 1--4, 5\\,000 frames), Sim(3) ATE RMSE (m). All eight runs were\n"
        "replayed with the depth-scale head active, so the EKF row is the\n"
        "scale-corrected EKF (EKF+scale in Table~\\ref{tab:main}) and the loop line with\n"
        "re-anchoring off (S2off) is the full system; the unscaled core was not\n"
        "replayed in this batch and is not listed. Last two rows: paired difference\n"
        "$a-b$ (m) with the one-sided Wilcoxon $p$ in brackets; at $n=4$ the smallest\n"
        "attainable $p$ is $0.0625$.}",
        "\\caption{Second fixed-start repeat set: Town03 and Town10HD, 4 traffic seeds\n"
        "each (seeds 1--4, 5\\,000 frames), Sim(3) ATE RMSE (m). All runs were replayed\n"
        "with the depth-scale head active: the EKF row is EKF+scale of\n"
        "Table~\\ref{tab:main}, and the loop line (S2off) is the full system; the unscaled\n"
        "core was not replayed here. Last two rows: paired difference $a-b$ (m),\n"
        "one-sided Wilcoxon $p$ in brackets (smallest attainable $0.0625$ at $n=4$).}",
        "Table XVI caption",
    )

    # IV-N sentence + Table XVII caption tighten
    t = sub(
        t,
        "recall on 00/05/06, on the $0.94$-gated rows; the $0.90$-gated population of\n"
        "Fig.~\\ref{fig:populations} has $1\\,450$ true revisits and the same $300$\n"
        "kept), so the patch row is not deployed there.",
        "recall on 00/05/06; Table~\\ref{tab:gates} uses the $0.94$-gated pairs, while\n"
        "Fig.~\\ref{fig:populations} uses the $0.90$ gate), so the patch row is not\n"
        "deployed there.",
        "IV-N gate note",
    )
    t = sub(
        t,
        "of the 1036 patch pairs with cosine above $0.9$, thresholded at $0.30$. Candidates for the towns come from moving frames only (\\S\\ref{sec:exp:abl}), with no similarity gate; the KITTI rows are the candidate pairs above the $0.94$ similarity gate (the $0.90$ gate population of Fig.~\\ref{fig:populations} is a superset). The true-edge column counts the positives in\n"
        "each population. Cells are precision / recall in percent; the patch column is left empty where the gate is\n"
        "not needed because the acceptance rate stays below the saturation trigger.\n"
        "KITTI~07 is omitted as in-sample (see the limit in \\S\\ref{sec:discussion}).}",
        "of the 1036 patch pairs with cosine above $0.9$, thresholded at $0.30$. Town\n"
        "candidates come from moving frames only (\\S\\ref{sec:exp:abl}), without a\n"
        "similarity gate; the KITTI rows are the candidate pairs above the $0.94$\n"
        "similarity gate (Fig.~\\ref{fig:populations} uses $0.90$, a superset). True\n"
        "edges counts the positives per population. Cells are precision / recall in\n"
        "percent; the patch column is left empty where the acceptance rate stays below\n"
        "the saturation trigger. KITTI~07 is omitted as in-sample\n"
        "(\\S\\ref{sec:discussion}).}",
        "Table XVII caption",
    )

    # V discussion trims
    t = sub(
        t,
        "Against an external\n"
        "VIO (ORB-SLAM3, VINS-Fusion, OpenVINS) we cannot compare fairly here: those\n"
        "systems are tuned for their own sensor suites, and the constants of this core are\n"
        "fixed across every run in the paper, so any cross-system table would measure the\n"
        "re-tuning rather than the architecture; the KITTI rows are therefore compared\n"
        "against the variants of this code, and the boundary of the claim is the\n"
        "verification layer, not the filter.",
        "Against an external\n"
        "VIO (ORB-SLAM2, VINS-Mono, VINS-Fusion) we cannot compare fairly here: those\n"
        "systems are tuned for their sensor suites and this core's constants are fixed\n"
        "across every run, so a cross-system table would measure re-tuning; the KITTI\n"
        "rows are compared against variants of this code, and the claim's boundary is\n"
        "the verification layer, not the filter.",
        "V external VIO",
    )
    t = sub(
        t,
        "What survives is therefore narrower and easier to check than the original\n"
        "framing: an audit that says a descriptor cannot decide alone\n"
        "(\\S\\ref{sec:exp:vpr}), a verifier scored as a detection problem on a fixed\n"
        "population (\\S\\ref{sec:exp:patch}), the same verifier measured across three\n"
        "front ends (\\S\\ref{sec:exp:transfer}) and on a cross-season route\n"
        "(\\S\\ref{sec:exp:nordland}), and a closed-loop protocol that turns the decisions\n"
        "into trajectories (\\S\\ref{sec:exp}). What does not survive: any claim that the\n"
        "frozen descriptor is the best retriever, any claim that the patch term is a\n"
        "better ranker than a trained one, and any real-drive accuracy claim for the\n"
        "monocular BILM estimator beyond the KITTI~07 VO and EKF rows (the KITTI\n"
        "$00/05/06$ results of \\S\\ref{sec:exp:loop} are for the stereo front-end graph\n"
        "protocol).",
        "What survives is narrower: an audit that says a descriptor cannot decide alone\n"
        "(\\S\\ref{sec:exp:vpr}), a verifier scored as detection on a fixed population\n"
        "(\\S\\ref{sec:exp:patch}) and across three front ends (\\S\\ref{sec:exp:transfer})\n"
        "and a cross-season route (\\S\\ref{sec:exp:nordland}), and a closed-loop protocol\n"
        "turning decisions into trajectories (\\S\\ref{sec:exp}). What does not survive:\n"
        "any claim that the frozen descriptor is the best retriever, that the patch term\n"
        "is a better ranker than a trained one, and any real-drive accuracy claim for\n"
        "the monocular BILM estimator beyond the KITTI~07 VO and EKF rows (the KITTI\n"
        "$00/05/06$ results of \\S\\ref{sec:exp:loop} are for the stereo front-end graph\n"
        "protocol).",
        "V closing",
    )

    open(TEX, "w", encoding="utf-8").write(t)
    open(BIB, "w", encoding="utf-8").write(bib)
    print("wrote", TEX)
    print("wrote", BIB)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#!/usr/bin/env python3
"""Apply the v6 review (3 P0 + 2 P1 + 4 P2) to the TIP manuscript.

Each replacement is asserted to occur exactly once so a stale draft fails loudly.
Run from the repository root:  python tools/paper/revise_v6.py
"""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEX = os.path.join(ROOT, "paper", "bilm_tip.tex")
BIB = os.path.join(ROOT, "paper", "refs.bib")


def sub(text: str, old: str, new: str, tag: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"[{tag}] expected 1 occurrence, found {n}:\n{old[:160]}")
    return text.replace(old, new)


def main() -> int:
    with open(TEX, encoding="utf-8") as fh:
        t = fh.read()
    with open(BIB, encoding="utf-8") as fh:
        bib = fh.read()

    # ---- P2-3: 48.4% is a population mean (abstract + contribution 1)
    t = sub(
        t,
        "($48.4\\%$ of patch pairs above $0.9$ agreement for a true revisit against $2.0\\%$\n"
        "for a false candidate). Read as a front end",
        "($48.4\\%$ of patch pairs above $0.9$ agreement on average for a true revisit against\n"
        "$2.0\\%$ for a false candidate). Read as a front end",
        "P2-3 abstract",
    )
    t = sub(
        t,
        "A true revisit puts $48.4\\%$ of its $1036$ patch pairs above $0.9$ agreement, a false\n"
        "candidate $2.0\\%$;",
        "A true revisit puts $48.4\\%$ of its $1036$ patch pairs above $0.9$ agreement on\n"
        "average, a false candidate $2.0\\%$;",
        "P2-3 contribution 1",
    )

    # ---- P0-3: 10 m retrieval positives, not the <5 m loop-verification labels
    t = sub(
        t,
        "keeps every true revisit inside ten proposals, which turns the final decision",
        "keeps every $10$\\,m retrieval positive inside ten proposals, which turns the final decision",
        "P0-3 abstract",
    )
    t = sub(
        t,
        "the cheap stage keeps every\n"
        "true edge inside ten proposals (recall@$10=1.00$) at $0.40$\\,MMAC per candidate,",
        "the cheap stage keeps every\n"
        "$10$\\,m retrieval positive inside ten proposals (recall@$10=1.00$) at $0.40$\\,MMAC per candidate,",
        "P0-3 contribution 2",
    )
    t = sub(
        t,
        "No candidate is re-mined, so every row is the same\n"
        "image pair with the same label as in Table~\\ref{tab:gates}.",
        "No candidate is re-mined: every row is one of the candidate pairs scored for\n"
        "Fig.~\\ref{fig:cascade}, with the same label. That label is a $10$\\,m retrieval\n"
        "positive --- top-10 candidates per stride-$5$ frame at arc separation at least\n"
        "$50$\\,m and heading difference at most $60^\\circ$, positive when ground-truth\n"
        "positions lie within $10$\\,m --- not the $<5$\\,m loop-verification positive of\n"
        "Table~\\ref{tab:gates}; KITTI~07 appears here although Table~\\ref{tab:gates}\n"
        "omits it as in-sample.",
        "P0-3 IV-D label",
    )
    t = sub(
        t,
        "this front end proposes costs $0.7$\\,s, and the shortlist retains every true\n"
        "edge in each of the three sequences that have one---Town05, Town07 and\n"
        "KITTI~07 (recall@$10=1.00$; recall@$1$ is $0.05$, $0.18$ and $0.12$\n"
        "respectively, so the ordering inside the shortlist is left to the verifier).",
        "this front end proposes costs $0.7$\\,s, and the shortlist retains every $10$\\,m\n"
        "retrieval positive in each of the three sequences that have one---Town05,\n"
        "Town07 and KITTI~07 (recall@$10=1.00$; recall@$1$, the fraction of queries with\n"
        "a positive whose top-ranked entry is one, is $0.05$, $0.18$ and $0.12$, so the\n"
        "ordering inside the shortlist is left to the verifier).",
        "P0-3 IV-D shortlist",
    )

    # ---- P2-2: Fig. 4 query set provenance
    t = sub(
        t,
        "the three sequences whose top-10 shortlist holds a positive ($143$ queries:\n"
        "$44$, $76$, $23$); the retrieval positive is $10$\\,m as in\n"
        "Tables~\\ref{tab:vpr} and \\ref{tab:desc}, distinct from the $<5$\\,m\n"
        "loop-verification positive of \\S\\ref{sec:exp:abl}. At one proposal",
        "the three sequences whose top-10 shortlist holds a positive ($143$ queries:\n"
        "$44$, $76$, $23$). The queries are strided-$5$ frames whose top-10 shortlist\n"
        "contains a $10$\\,m retrieval positive ($44$ of $1\\,000$ Town05, $76$ of\n"
        "$1\\,000$ Town07, $23$ of $221$ KITTI~07 samples); candidates may lie before or\n"
        "after the query ($\\ge50$\\,m arc, heading within $60^\\circ$), so this is a\n"
        "bidirectional shortlist query set, not the past-only set of\n"
        "Table~\\ref{tab:desc} ($25$, $76$, $16$) or the all-frame Table~\\ref{tab:vpr}.\n"
        "The positive is $10$\\,m, distinct from the $<5$\\,m loop-verification positive\n"
        "of \\S\\ref{sec:exp:abl}. At one proposal",
        "P2-2 Fig4 caption",
    )

    # ---- P1-1: Full column in Table III, precise repeat provenance
    t = sub(
        t,
        "core, the EKF with the depth-scale branch (EKF+scale), and the loop line. All\n"
        "numbers in the table are regenerated from the released frames-free bundle by\n"
        "\\texttt{experiments/reproduce\\_tip\\_numbers.py}; repeat-run statistics are in\n"
        "Section~\\ref{sec:exp:repeats}.",
        "core, the EKF with the depth-scale branch (EKF+scale), the loop line, and the\n"
        "full system. All numbers in the table are single archived runs, regenerated\n"
        "from the released frames-free bundle by\n"
        "\\texttt{experiments/reproduce\\_tip\\_numbers.py}; repeat-run estimates are in\n"
        "Section~\\ref{sec:exp:repeats} and not in this table.",
        "P1-1 IV-B opening",
    )
    t = sub(
        t,
        "CARLA-trained head and is not run on KITTI; with the loop line it forms the\n"
        "full system, whose single runs on the four towns are $18.07$ (Town05), $15.31$\n"
        "(Town03), $28.75$ (Town07) and $14.44$\\,m (Town10HD) and whose repeats are the\n"
        "Full rows of Table~\\ref{tab:repeats}.",
        "CARLA-trained head and is not run on KITTI, where the full system is the loop\n"
        "line ($18.45$ and $37.40$\\,m). On the towns the full system adds the verified\n"
        "loops to EKF+scale: $18.07$, $15.31$, $28.75$ and $14.44$\\,m. Of the repeat\n"
        "sets only Town05 carries a full-system row with the unscaled core beside it\n"
        "(Table~\\ref{tab:repeats}); Table~\\ref{tab:p2repeats} repeats EKF+scale and\n"
        "the full system (loop line, re-anchoring off) on Town03 and Town10HD, and\n"
        "does not re-run the unscaled core.",
        "P1-1 IV-B repeats",
    )
    t = sub(
        t,
        "\\caption{Sim(3) ATE RMSE (m) on the six sequences (released bundle; single\n"
        "runs). EKF+scale is the core with the depth-scale branch (CARLA towns only);\n"
        "the loop line is the core plus verified loops, without that branch. Town rows\n"
        "are archived single runs; repeat estimates are in\n"
        "Tables~\\ref{tab:repeats} and \\ref{tab:p2repeats}.}",
        "\\caption{Sim(3) ATE RMSE (m) on the six sequences (archived single runs).\n"
        "EKF+scale is the core with the depth-scale branch (CARLA towns only); the loop\n"
        "line is the core plus verified loops, without that branch; Full is EKF+scale\n"
        "plus verified loops (on KITTI, where the scale branch is not run, Full equals\n"
        "the loop line). Repeat estimates, which differ from these single runs, are in\n"
        "Tables~\\ref{tab:repeats} and \\ref{tab:p2repeats}.}",
        "P1-1 Table III caption",
    )
    t = sub(
        t,
        "\\label{tab:main}\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}lrrrrr@{}}\n"
        "\\toprule\n"
        "Sequence & Length (m) & VO & EKF & EKF+scale & Loop line \\\\\n"
        "\\midrule\n"
        "Town05     & 485.6 & 48.26 & 44.44 & 20.10 & 41.14 \\\\\n"
        "Town03     & 473.5 & 49.10 & 23.36 & 16.07 & 22.91 \\\\\n"
        "Town07     & 617.9 & 50.07 & 40.64 & 27.90 & 39.49 \\\\\n"
        "Town10HD   & 452.3 & 35.86 & 18.61 & 14.44 & 18.61 \\\\\n"
        "KITTI07    & 692.1 & 27.84 & 22.09 & --    & 18.45 \\\\\n"
        "KITTI09    &  --   & 207.83 & 40.13 & --   & 37.40 \\\\\n",
        "\\label{tab:main}\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{2.5pt}\n"
        "\\begin{tabular}{@{}lrrrrrr@{}}\n"
        "\\toprule\n"
        "Sequence & Length (m) & VO & EKF & EKF+scale & Loop line & Full \\\\\n"
        "\\midrule\n"
        "Town05     & 485.6 & 48.26 & 44.44 & 20.10 & 41.14 & 18.07 \\\\\n"
        "Town03     & 473.5 & 49.10 & 23.36 & 16.07 & 22.91 & 15.31 \\\\\n"
        "Town07     & 617.9 & 50.07 & 40.64 & 27.90 & 39.49 & 28.75 \\\\\n"
        "Town10HD   & 452.3 & 35.86 & 18.61 & 14.44 & 18.61 & 14.44 \\\\\n"
        "KITTI07    & 692.1 & 27.84 & 22.09 & --    & 18.45 & 18.45 \\\\\n"
        "KITTI09    &  --   & 207.83 & 40.13 & --   & 37.40 & 37.40 \\\\\n",
        "P1-1 Table III body",
    )

    # ---- P0-1: two descriptor gates, one label set; explain 871 vs 774 explicitly
    t = sub(
        t,
        "sits on the other population. Of the 871, 375 and 204 true revisits that pass the\n"
        "descriptor gate, the same threshold keeps 162, 66 and 72 --- $18.6$, $17.6$ and\n"
        "$35.3$ percent, the 300 constraints of Table~\\ref{tab:constraint_prec}. A descriptor",
        "sits on the other population. Of the 871, 375 and 204 true revisits that pass\n"
        "this $0.90$ descriptor gate, the same threshold keeps 162, 66 and 72 --- $18.6$,\n"
        "$17.6$ and $35.3$ percent, the 300 constraints of\n"
        "Table~\\ref{tab:constraint_prec}. These denominators are not those of\n"
        "Table~\\ref{tab:gates}, which scores the subset of candidate pairs above the\n"
        "deployed $0.94$ similarity gate: on that subset the same labels give 774, 338\n"
        "and 190 true edges and the identical 300 accepted pairs read $20.9$, $19.5$ and\n"
        "$37.9$ percent. The difference is the descriptor gate, not the labels or the\n"
        "patch threshold. A descriptor",
        "P0-1 IV-F paragraph",
    )
    t = sub(
        t,
        "threshold keeps $162$, $66$ and $72$ of the $871$, $375$ and $204$ revisits.}",
        "threshold keeps $162$, $66$ and $72$ of the $871$, $375$ and $204$ revisits above\n"
        "this $0.90$ gate (at the $0.94$ similarity gate of Table~\\ref{tab:gates} the\n"
        "same $300$ pairs are kept out of $774$, $338$ and $190$).}",
        "P0-1 Fig6 caption",
    )
    t = sub(
        t,
        "$1\\,302$ true edges of Table~\\ref{tab:gates} ($20.9\\%$, $19.5\\%$, $37.9\\%$\n"
        "recall on 00/05/06), so the patch row is not deployed there.",
        "$1\\,302$ true edges of Table~\\ref{tab:gates} ($20.9\\%$, $19.5\\%$, $37.9\\%$\n"
        "recall on 00/05/06, on the $0.94$-gated rows; the $0.90$-gated population of\n"
        "Fig.~\\ref{fig:populations} has $1\\,450$ true revisits and the same $300$\n"
        "kept), so the patch row is not deployed there.",
        "P0-1 IV-N sentence",
    )
    t = sub(
        t,
        "of the 1036 patch pairs with cosine above $0.9$, thresholded at $0.30$. Candidates for the towns come from moving frames only (\\S\\ref{sec:exp:abl}), and the true-edge column counts the positives in\n"
        "each population.",
        "of the 1036 patch pairs with cosine above $0.9$, thresholded at $0.30$. Candidates for the towns come from moving frames only (\\S\\ref{sec:exp:abl}), with no similarity gate; the KITTI rows are the candidate pairs above the $0.94$ similarity gate (the $0.90$ gate population of Fig.~\\ref{fig:populations} is a superset). The true-edge column counts the positives in\n"
        "each population.",
        "P0-1 Table XVII caption",
    )

    # ---- P0-2: P2 repeat batch ran with the scale head active; EKF row is EKF+scale
    t = sub(
        t,
        "traffic seeds each (seeds 1--4, 5\\,000 frames, 20 vehicles and 20 pedestrians).\n"
        "In this batch the depth-scale replay left the EKF trajectory identical to the\n"
        "core output, so only VO, EKF and the loop line with re-anchoring off are\n"
        "scored (Table~\\ref{tab:p2repeats}). On Town10HD the loop line is below the\n"
        "EKF core in all four repeats, $-0.80\\pm0.52$\\,m ($p=0.0625$, the smallest\n"
        "attainable for $n=4$); on Town03 it is not, $+0.38\\pm1.65$\\,m, better in 3 of\n"
        "4 ($p=0.44$). With four repeats no test can fall below $0.0625$, so this set\n"
        "is reported as spread and direction rather than as significance, and read\n"
        "together with the Town05 result it locates the loop-line contribution on the\n"
        "fixed-start routes as small and town-dependent. Both towns reproduce the\n"
        "EKF-over-VO margin in all four repeats ($p=0.0625$).",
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
        "P0-2 IV-M paragraph",
    )
    t = sub(
        t,
        "\\caption{Second fixed-start repeat set: Town03 and Town10HD, 4 traffic seeds\n"
        "each (seeds 1--4, 5\\,000 frames), Sim(3) ATE RMSE (m). The depth-scale replay\n"
        "left the EKF trajectory unchanged in this batch, so EKF+scale is not listed;\n"
        "the loop line runs with re-anchoring off (S2off). Last two rows: paired\n"
        "difference $a-b$ (m) with the one-sided Wilcoxon $p$ in brackets; at $n=4$\n"
        "the smallest attainable $p$ is $0.0625$.}",
        "\\caption{Second fixed-start repeat set: Town03 and Town10HD, 4 traffic seeds\n"
        "each (seeds 1--4, 5\\,000 frames), Sim(3) ATE RMSE (m). All eight runs were\n"
        "replayed with the depth-scale head active, so the EKF row is the\n"
        "scale-corrected EKF (EKF+scale in Table~\\ref{tab:main}) and the loop line with\n"
        "re-anchoring off (S2off) is the full system; the unscaled core was not\n"
        "replayed in this batch and is not listed. Last two rows: paired difference\n"
        "$a-b$ (m) with the one-sided Wilcoxon $p$ in brackets; at $n=4$ the smallest\n"
        "attainable $p$ is $0.0625$.}",
        "P0-2 Table XVI caption",
    )
    t = sub(
        t,
        "VO                  & 47.21 $\\pm$ 2.45 & 41.23 $\\pm$ 9.06 \\\\\n"
        "EKF                 & 24.18 $\\pm$ 8.21 & 12.83 $\\pm$ 2.97 \\\\\n"
        "Loop line (S2off)   & 24.56 $\\pm$ 9.74 & 12.02 $\\pm$ 3.16 \\\\\n"
        "\\midrule\n"
        "EKF $-$ VO          & $-23.03 \\pm 7.22$ (0.0625) & $-28.41 \\pm 9.01$ (0.0625) \\\\\n"
        "Loop line $-$ EKF   & $+0.38 \\pm 1.65$ (0.44)    & $-0.80 \\pm 0.52$ (0.0625) \\\\\n",
        "VO                  & 47.21 $\\pm$ 2.45 & 41.23 $\\pm$ 9.06 \\\\\n"
        "EKF+scale           & 24.18 $\\pm$ 8.21 & 12.83 $\\pm$ 2.97 \\\\\n"
        "Full (S2off)        & 24.56 $\\pm$ 9.74 & 12.02 $\\pm$ 3.16 \\\\\n"
        "\\midrule\n"
        "EKF+scale $-$ VO    & $-23.03 \\pm 7.22$ (0.0625) & $-28.41 \\pm 9.01$ (0.0625) \\\\\n"
        "Full $-$ EKF+scale  & $+0.38 \\pm 1.65$ (0.44)    & $-0.80 \\pm 0.52$ (0.0625) \\\\\n",
        "P0-2 Table XVI rows",
    )
    t = sub(
        t,
        "odometry $00/05/06$; on fixed-start town routes the repeats show no established\n"
        "margin over the scale-corrected EKF (Town05 $p=0.78$) or the EKF core (Town03\n"
        "$p=0.44$). An untuned gate lowers held-out KITTI~09 shape error by 6.8\\%, and an",
        "odometry $00/05/06$; on fixed-start town routes the repeats show no established\n"
        "margin over the scale-corrected EKF on Town05 ($p=0.78$) or Town03 ($p=0.44$),\n"
        "while on Town10HD the full system is lower in all four repeats ($p=0.0625$). An\n"
        "untuned gate lowers held-out KITTI~09 shape error by 6.8\\%, and an",
        "P0-2 abstract",
    )

    # ---- P1-2: Table XIV caption pair counts, split per sequence
    t = sub(
        t,
        "moving-frame draw of \\S\\ref{sec:exp:abl}. Row pair counts are shortlist pairs\n"
        "(at most $10N_q$: $4\\,616$--$5\\,759$ for Town05/Town07 at $597$ and $512$\n"
        "queries, $2\\,099$--$2\\,121$ for KITTI~07 at $215$), not the $2\\,784$--$2\\,819$",
        "moving-frame draw of \\S\\ref{sec:exp:abl}. Row pair counts are shortlist pairs\n"
        "(at most $10N_q$): $5\\,759$, $5\\,495$ and $5\\,211$ for Town05 at $597$\n"
        "queries; $4\\,849$, $4\\,618$ and $4\\,616$ for Town07 at $512$; $2\\,099$--$2\\,121$\n"
        "for KITTI~07 at $215$---not the $2\\,784$--$2\\,819$",
        "P1-2 Table XIV caption",
    )

    # ---- P2-4: monocular vs stereo graph protocol + correct VIO citations
    t = sub(
        t,
        "Tightly coupled VIO (VINS-Mono/Fusion, ORB-SLAM3, OpenVINS)\n"
        "\\cite{VinsFusion2018,MurArtal2017} fuses visual and inertial factors in a",
        "Tightly coupled VIO (VINS-Mono/Fusion, ORB-SLAM3, OpenVINS)\n"
        "\\cite{Qin2018,VinsFusion2018,Campos2021,Geneva2020} fuses visual and inertial factors in a",
        "P2-4 II-C citation",
    )
    t = sub(
        t,
        "transfer zero-shot to real KITTI imagery, so the real-drive evaluation uses\n"
        "VO and EKF rows only, and the depth-scale numbers are not repeated as results.",
        "transfer zero-shot to real KITTI imagery, so the monocular real-drive\n"
        "trajectory table uses VO and EKF rows only, and the depth-scale numbers are not\n"
        "repeated as results.",
        "P2-4 V(ii)",
    )
    t = sub(
        t,
        "better ranker than a trained one, and any real-drive accuracy claim beyond the\n"
        "KITTI~07 VO and EKF rows.",
        "better ranker than a trained one, and any real-drive accuracy claim for the\n"
        "monocular BILM estimator beyond the KITTI~07 VO and EKF rows (the KITTI\n"
        "$00/05/06$ results of \\S\\ref{sec:exp:loop} are for the stereo front-end graph\n"
        "protocol).",
        "P2-4 V closing",
    )

    # ---- references: fix VINS-Fusion entry, add ORB-SLAM3 and OpenVINS
    bib = sub(
        bib,
        "@article{VinsFusion2018,\n"
        "  author={Qin, Tong and Cao, Shaozu and Pan, Jie and Shen, Shaojie},\n"
        "  title={A General Optimisation-Based Framework for Global Pose Estimation with Multiple Sensors},\n"
        "  journal={IET Cyber-Systems and Robotics},\n"
        "  volume={7},\n"
        "  number={1},\n"
        "  pages={e70023},\n"
        "  year={2025},\n"
        "  doi={10.1049/csy2.70023}\n"
        "}",
        "@article{VinsFusion2018,\n"
        "  author  = {Qin, Tong and Cao, Shaozu and Pan, Jie and Shen, Shaojie},\n"
        "  title   = {{VINS-Fusion}: A General Optimization-Based Framework for Global Pose Estimation with Multiple Sensors},\n"
        "  journal = {arXiv preprint arXiv:1901.03642},\n"
        "  year    = {2019}\n"
        "}",
        "refs VinsFusion2018",
    )
    if "Campos2021" not in bib:
        bib += (
            "\n@article{Campos2021,\n"
            "  author  = {Campos, Carlos and Elvira, Richard and G{\\'o}mez Rodr{\\'i}guez, Juan J. and Montiel, Jos{\\'e} M. M. and Tard{\\'o}s, Juan D.},\n"
            "  journal = {IEEE Transactions on Robotics},\n"
            "  title   = {{ORB-SLAM3}: An Accurate Open-Source Library for Visual, Visual--Inertial, and Multimap {SLAM}},\n"
            "  year    = {2021},\n"
            "  volume  = {37},\n"
            "  number  = {6},\n"
            "  pages   = {1874--1890},\n"
            "  doi     = {10.1109/TRO.2021.3075644}\n"
            "}\n"
            "\n@inproceedings{Geneva2020,\n"
            "  author    = {Geneva, Patrick and Eckenhoff, Kevin and Lee, Woosik and Yang, Yulin and Huang, Guoquan},\n"
            "  title     = {{OpenVINS}: A Research Platform for Visual-Inertial Estimation},\n"
            "  booktitle = {Proceedings of the IEEE International Conference on Robotics and Automation},\n"
            "  pages     = {4666--4672},\n"
            "  year      = {2020},\n"
            "  doi       = {10.1109/ICRA40945.2020.9196524}\n"
            "}\n"
        )

    with open(TEX, "w", encoding="utf-8") as fh:
        fh.write(t)
    with open(BIB, "w", encoding="utf-8") as fh:
        fh.write(bib)
    print("wrote", TEX)
    print("wrote", BIB)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
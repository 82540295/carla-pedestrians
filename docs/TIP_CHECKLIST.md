# TIP submission checklist

Status as of 2026-12-30. `[x]` done in this workspace; `[ ]` requires author or
submission-portal action. The initial TIP submission limit is 13 double-column
pages including references; the current main PDF is exactly 13 pages.

## A. Manuscript and supplement

- [x] Main manuscript `paper/bilm_tip.tex` compiles with IEEEtran (journal,
      two-column, 10 pt) to 13 pages, 0 overfull boxes, 0 undefined references.
- [x] Abstract ≤ 250 words; Index Terms present; no `TBD`/`\pending` markers.
- [x] Supplement `paper/bilm_tip_supp.tex` compiles to 6 pages (S1–S6),
      0 overfull boxes.
- [x] S5 added: threshold sensitivity (cosine, patch, ORB inlier share), gate
      component ablation, and label-free saturation monitor (25% trigger).
- [x] S6 added: human-process mapping table (Table S6), first-gate decision
      trace (Table S7), passive second-glance boundary (Table S8).
- [x] Main paper cites Supplementary Material S5 in §IV-N and S6 in §IV-G.
- [x] Data and Code Availability gives public branch URLs for code and the
      frames-free bundle.
- [x] Table/figure numbering and cross-references audited by
      `tools/paper/audit_tex.py`.
- [x] Numbers checked against the results tree by
      `tools/paper/check_numbers.py` (0 missing).
- [x] 56 unit tests pass (`python -m unittest discover -s tests -q`).
- [ ] Check final PDF in the submission portal after upload (font embedding,
      figure legibility, page count, line breaks).

## B. Experiments and reproducibility (complete)

- [x] Sequence-level VPR audit, external descriptor comparisons (CosPlace,
      EigenPlaces, DINOv2-VLAD), and Nordland cross-season protocol.
- [x] Patch-agreement verifier population study; SuperPoint–SuperGlue and
      LightGlue comparisons.
- [x] KITTI 00/05/06 public benchmark and held-out KITTI 09 check.
- [x] Multi-seed repeat runs with paired one-sided Wilcoxon tests.
- [x] Efficiency (parameters, MACs, CPU latency) and memory accounting.
- [x] Gate sweeps, component ablation, and saturation monitor (S5,
      `experiments/loop_closure/`).
- [x] Human-process mapping, first-gate decision trace, and passive
      second-glance boundary (S6, `decision_trace.py` and `second_glance.py`).
- [x] Frames-free reproduction bundle on branch `repro-assets-kbs`; public code
      on branch `tip` at <https://github.com/82540295/carla-pedestrians>.
- [ ] Regenerate `experiments/reproduce_report.json` only if the bundle is
      changed before submission; current report is PASS 218 / FAIL 0 / SKIP 1.

## C. Author and compliance actions (portal)

- [ ] Confirm the KBS submission was formally rejected or withdrawn. IEEE does
      not allow a manuscript under review elsewhere. Select the matching
      cover-letter variant in `paper/cover_letter_tip_v2.tex`
      (A = rejected, B = major revision/withdrawn, C = accepted); current
      active variant is A.
- [ ] Confirm authorship order, affiliations, corresponding author e-mail
      (`open@hutb.edu.cn` is currently printed), and ORCID for all five authors.
- [ ] Confirm funding numbers in the Acknowledgment and prepare the
      conflict-of-interest / AI-use disclosures required by the portal.
- [ ] Run an iThenticate/similarity check against the KBS version; keep the
      point-by-point relation statement in the cover letter.
- [ ] Prepare 3 related papers with DOIs and a one-sentence difference for each
      (the portal asks for this), plus suggested reviewers and any exclusions.
- [ ] Upload main PDF (13 pages), supplement PDF (6 pages), cover letter, and
      LaTeX/source files; enter the code/bundle URLs in the portal if requested.

## D. Final checks

- [ ] Main PDF exactly 13 pages; supplement 6 pages.
- [ ] `grep -c pending paper/bilm_tip.tex` = 0.
- [ ] Final PDF, supplement, and cover letter copied to the submission folder.
- [x] Cover letter updated with date and current S5 numbers; PDF regenerated on
      2026-12-29.
# TIP submission checklist (living document)

Status legend: `[x]` done in this workspace · `[ ]` pending · `[~]` partially done.

## A. Eligibility and compliance (settle first)

- [ ] **Resolve the KBS submission status.** IEEE requires the manuscript not to be under
      review elsewhere. Withdraw the KBS submission or wait for its decision before
      submitting to TIP; treat the TIP version as a substantially extended work
      (new contributions + new experiments, not a reformat).
- [ ] Confirm authorship/affiliation and ORCID for all five authors in ScholarOne.
- [ ] IEEE copyright form + AI-generated-content disclosure (IEEE policy).
- [ ] No self-plagiarism / text overlap with the KBS preprint (run iThenticate before upload).
- [ ] Data and code availability statement (draft is in `paper/bilm_tip.tex`).
- [ ] Cover letter (draft: `paper/cover_letter_tip.tex`).

## B. Format (IEEE TIP)

- [x] IEEEtran journal class, two-column, 10 pt (`paper/bilm_tip.tex`, `IEEEtran.cls`/`IEEEtran.bst` in `paper/`).
- [x] Abstract word count: 193 words (limit 250).
- [x] Index Terms present (alphabetical).
- [x] Compiles locally with pdflatex + bibtex, 0 warnings (5-page draft, 4 tables).
- [ ] Final page count ≤ 14 pages including references (check against the current
      Information for Authors page limit; overlength charges apply beyond it).
- [ ] All `[TBD: ...]` markers removed (`grep -c '\\pending' paper/bilm_tip.tex` = 0).
- [ ] Figure fonts legible at two-column width; quantitative figures dominate schematic ones.
- [ ] References: cite recent TIP papers on VPR / depth / VIO; check citation style.
- [ ] Remove the working-draft draft markers and the "working manuscript skeleton" footnote.

## C. Positioning and claims

- [x] Title re-framed around image-level contributions.
- [x] "Structural rather than competitive" removed; three quantitative contributions listed.
- [x] KBS-only artifacts removed from the manuscript (knowledge-layer headline, CRediT, highlights, response letter).
- [ ] Every contribution bullet backed by a table/figure produced before submission:
  - [~] #1 patch-consistent verification → VPR benchmark table (Recall@N / PR curves):
        sequence-level audit of the frozen descriptor done (Table III, `experiments/vpr_bench/`),
        external benchmarks still pending (see D).
  - [ ] #2 frequency-domain fusion → ablation + real VIO comparison table.
  - [ ] #3 reproducible package → reproduction report referenced in the Data availability section.
- [ ] Claims carried from KBS cleaned per `docs/REVISION_MAP.md` §2 (closed-loop wording, in-sample KITTI 07, scale head).

## D. Experiments to add (the bulk of the work)

- [x] **Sequence-level VPR audit on the released bundle** (`bilm.vpr`, `experiments/vpr_bench/run_sequence_vpr.py`):
      recall@1/5/10 of the frozen DINOv2-S descriptor on the six sequences, event-level
      cosine-threshold sweep, in-sample fine-tuned reference → `RESULTS.md`, paper Table III.
- [x] **Patch-agreement verifier as a scored population** (`experiments/patch_verify/run_patch_verify.py`):
      frames re-encoded with DINOv2-S (matches the shipped embeddings to cosine 1.00000), top-10
      shortlist per query, 32 210 pairs / 806 true edges; AP, PR curves, residual profile and
      precision/recall at the deployed gate → `PR_PATCH.md`, paper Table III + Fig. 4.
      Finding: not a better retrieval score (AP 0.382 cosine vs 0.058 patch), but a same-viewpoint
      precision filter (Town07 28.5% → 48.7% precision at 93.1% recall).
- [~] **VPR benchmark**: trained descriptors against the frozen one, plus a cross-season set.
      *Done / in progress (`experiments/vpr_external/`):* `run_descriptor_compare.py` scores
      CosPlace and EigenPlaces (ResNet50, 2048-d, `torch.hub`) against the frozen DINOv2-S on
      the six sequences of the paper under the Table IV protocol (stride 5, ≥50 m back,
      10 m positivity), and re-encoding reproduces the shipped embeddings at cosine 1.000000.
      `fetch_nordland.py` + `--protocol nordland` implement the cross-season protocol
      (gallery/query seasons, place tolerance, verification stage on the top-10 shortlist).
      *Host limits (2026-12-23):* `huggingface.co` returns 502 and the mirror CDN is throttled to
      ~0.1 MiB/s, so the 11 GB/season Nordland tarballs cannot be fetched here; GitHub release
      assets need a proxy (see `fetch_weights.py`). Oxford RobotCar needs registration.
      → Protocol A (six sequences) is the deliverable; Protocol B stays blocked on data access.
- [ ] **Real VIO/SLAM comparison**: KITTI odometry (00/02/05/07/08/09), EuRoC (MH01/MH03) —
      ORB-SLAM3, VINS-Mono/Fusion, OpenVINS, DROID-SLAM under the same protocol.
- [~] **Multi-seed statistics**: repeat sets with frozen parameters now reported
      (paper Tables IV–V, `experiments/multiseed_stats/`): Town05 route 5 complete repeats
      (seeds 2003, 2005–2008), closed-loop Town01 turnaround 6 repeats, and Town03 /
      Town10HD 4 traffic seeds each (P2 repeat set, seeds 1–4), mean ± std +
      one-sided paired Wilcoxon signed-rank tests. Still pending: ≥3–5 seeds for every
      headline cell (Town07 and the real drives are single runs), and the runner
      for new seeds.
- [~] **Ablations**: dual-stream gating; patch-agreement term; ORB-inlier gate;
      frequency crossover ω_c sweep; planar vs 6-DoF discussion.
      *Done (`experiments/ablation/`, paper Table VII):* descriptor pooling (mean / max /
      facade band) and the ORB-inlier gate scored on the fixed candidate population —
      max pooling +0.06 macro AP, ORB gate 83.5% precision / 94.0% recall on Town07 but
      3 matches on the median Town05 pair. *Remaining:* ω_c sweep (needs MATLAB re-runs) and
      the VIO comparison (blocked on external data).
- [x] **Front end vs verifier, separated**: CosPlace and EigenPlaces compared with the frozen
      descriptor on the same frames and protocol (`experiments/vpr_external/`, paper Table V),
      then the *same* verifier run on all three candidate populations
      (`run_gate_transfer.py`, paper Table VI). Result: threshold-free the patch term transports
      (AP 0.87 inside CosPlace's Town07 population, 0.65 inside EigenPlaces' one), thresholded
      it does not (0.94 admits 1 856 / 18 / 0 of Town07's 10 000 pairs, recalls 96.5 / 3.2 / 0),
      and on Town05 the deployed threshold admits nothing under either trained descriptor while
      EigenPlaces' shortlist holds 97.2% of the revisits. Written honestly: EigenPlaces beats the
      frozen front end on four of five sequences, so §IV-E/§V (v) claim the decision layer only.
      *Remaining:* Nordland (blocked by CDN speed; weights now all local).
- [x] **Efficiency**: parameters, FLOPs, CPU latency per frame, amortised verifier cost and
      memory → `experiments/efficiency/`, paper Table X (§IV-H): 22.06 M frozen params,
      31.93 GMAC/frame, 0.40 MMAC per verified candidate, verifier 1–2% of the encoder.
      *No GPU on the measuring host, so GPU latency is not reported.*
- [ ] **Scale head decision**: either retrain on real depth data (KITTI/DDAD) and compare
      with Metric3D / ZoeDepth, or drop the scale claim and state it as a limitation.
- [x] **KITTI 09 6.8% claim**: the 2026-12-01 re-run was restored into the local bundle
      on 2026-12-23; loop line 37.40 vs EKF 40.13 now reproduces (`docs/REPRODUCE_TIP.md` §5).
- [x] **Town05 NLM-fullsystem** trajectory restored into the local bundle (18.07 m; the
      previous copy was the loop line at 41.14 m).
- [x] **Closed-loop benchmark** cells now computed from the bundle: `a_final/trajectories.mat`
      (`exp_trajectory`, `imu_aided_traj`) + `loop_constraint_events.mat`; only the pre-S2
      trajectory (`terminal_pres2`) is not in the frames-free bundle (1 SKIP).

## E. Code and reproducibility (this workspace)

- [x] `bilm/` pure-Python package (sequences, seqio, geometry, metrics, gates, manifest, vpr, stats, CLI).
- [x] 41 unit tests pass (`python -m unittest discover -s tests`).
- [x] `experiments/reproduce_kbs_numbers.py`: PASS 218 / FAIL 0 / SKIP 1 / KNOWN_GAP 0 (bundle patched 2026-12-23).
- [x] Frozen reference numbers copied to `experiments/reference/`.
- [x] `experiments/vpr_bench/run_sequence_vpr.py` + `results_sequence_vpr.json` + `RESULTS.md`.
- [x] `experiments/multiseed_stats/compute_multiseed.py` + `results_multiseed.json` + `MULTISEED.md`
      (Town05 5 repeats, closed-loop 6 repeats, Town03/Town10HD P2 repeats 4+4, paired Wilcoxon).
- [x] `experiments/patch_verify/run_patch_verify.py` + `results_patch_verify.json` + `PR_PATCH.md`
      + `fig_pr_patch.pdf` (patch verifier population study).
- [x] `experiments/efficiency/run_efficiency.py` + `results_efficiency.json` + `EFFICIENCY.md`
      (encoder/verifier cost, amortised to 1–2% of the encoder per frame).
- [x] `legacy/` isolation; licence-encumbered modules removed from the tip branch.
- [x] `pyproject.toml`, `requirements.txt`, `docs/REPRODUCE_TIP.md`, new `README.md`.
- [ ] CI: LaTeX compile of `paper/bilm_tip.tex` + `python -m unittest` on push.
- [~] New experiment harness for D (VPR adapters, baseline wrappers, multi-seed runner):
      sequence-level VPR harness done; baseline wrappers and multi-seed runner pending.
- [ ] Data-availability text finalised (bundle URL / request procedure).

## F. Pre-submission checklist (fill on the final PDF)

- [ ] `grep -c pending paper/bilm_tip.tex` = 0; all tables/figures referenced.
- [ ] Abstract ≤ 250 words; Index Terms; corresponding author e-mail.
- [ ] Page limit; no overfull boxes; figures embedded, fonts not garbled.
- [ ] Similarity check; cover letter; suggested reviewers.
- [ ] `experiments/reproduce_report.json` regenerated with the final bundle.
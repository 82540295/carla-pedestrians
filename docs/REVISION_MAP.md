# REVISION_MAP — KBS snapshot → TIP submission

Source of truth for the KBS version: `legacy/neuro/kbs/` (tag `kbs-submission-20261211`, branch `hutb`).
Target: `paper/bilm_tip.tex` (TIP draft skeleton on branch `tip`).

Status vocabulary: `DONE` (already done in this workspace) · `TODO` (must be produced
before submission) · `DEMOTE` (kept but no longer a headline claim) · `DROP` (removed
from claims).

## 1. Title, abstract, contributions

| KBS version | TIP version | Status |
|---|---|---|
| Title: *BILM: Brain-Inspired Location and Mapping with Visual–Vestibular Pathway Fusion and Hippocampal–Entorhinal Spatial Representations* | *BILM: Dual-Stream Visual–Vestibular Fusion and Patch-Consistent Loop Verification for Resource-Constrained Monocular Localization* | DONE (draft; final wording TODO) |
| "The contributions are structural rather than competitive" | Deleted. Replaced by three image-level contributions (patch-consistent verification; frequency-domain fusion; reproducible package), each with quantitative claims or `[TBD: …]` markers | DONE |
| Contribution = auditable knowledge layer / three query schema / fixed-field records | DEMOTE to the *Experience Map and Re-Anchoring* subsection; not a contribution | DONE |
| Contribution = 10-state EKF core / 3-D grid cells / HD cells | Supporting method text only; headline claim is the fusion formulation | DONE |
| Abstract numbers: closed-loop 765.84 m → 6.69 m; held-out 6.8% | 6.8% kept in abstract, no pending note since the bundle patch of 2026-12-23 makes the regenerated KITTI09 row reproducible (§3); closed-loop number moved out of the abstract | DONE |

## 2. Claim → evidence fate

| KBS claim / evidence | TIP fate | Evidence status |
|---|---|---|
| Patch agreement separates true/false revisits: 17.2% / 11.1% vs 1.2–3.0% at cosine 0.9 | **PROMOTE** to contribution #1 (core image-analysis claim), but restated as a population result | MEASURED on 32 210 candidate pairs / 806 true edges (`experiments/patch_verify/`, paper Table III + Fig. 4): AP 0.382 cosine vs 0.058 patch (not a better retrieval score); median agreement 34.9% (<1 m residual) → 3.7% (5–10 m), so the two KBS numbers are the near-viewpoint end of the curve; as a second stage on Town07 precision 28.5% → 48.7% at 93.1% recall. DONE: front end compared against CosPlace and EigenPlaces on the six sequences (`experiments/vpr_external/`, paper Table V) and the verifier transported to all three candidate populations (paper Table VI): threshold-free the patch term ranks inside every population (AP 0.84 / 0.87 / 0.65 on Town07), thresholded the deployed 0.94 admits 1 856 / 18 / 0 pairs (recall 96.5 / 3.2 / 0), and on Town05 the best retriever (EigenPlaces, 97.2% R@10) is silenced by the deployed threshold. So the claim is scoped to the verifier and the decision layer, and the front end is declared replaceable (§V (v)). TODO: Nordland cross-season run (protocol implemented, data blocked by CDN speed; all three checkpoints are local now) |
| Frequency-domain fusion: $H_{\mathrm{LP}}+H_{\mathrm{HP}}=1$, crossover $\omega_c=10$ rad/s | **PROMOTE** to contribution #2 | TODO: full derivation, $\omega_c$ sweep ablation, real-VIO comparison |
| Dual-stream visual representation (ventral identity / dorsal structure) | KEEP as part of contributions #1–#2 | TODO: quantitative support (gating ablation) |
| Closed-loop benchmark: terminal drift 765.84 m → median 6.69 m, six repeated runs (Town01Turnaround) | DEMOTE to supplementary / one paragraph; call them "six repeated runs with fixed start pose", **not** "all six pairs" | TODO: reword; bundle cannot re-run it (see §3 SKIP) |
| Held-out KITTI 09: untuned gate lowers shape error by 6.8% (EKF 40.13 → loop line 37.40) | KEEP as evidence | VERIFIED: 2026-12-01 re-run restored into the bundle on 2026-12-23; 15/15 cells PASS |
| KITTI 07 loop line 18.45 m (in-sample fine-tuned embedding) | DEMOTE: in-sample bound only, not a main claim | TODO: reword table caption / text |
| Scale head (4.8k-param MLP, simulation-trained) | **DROP** from headline claims; stated as limitation §V (zero-shot transfer to KITTI fails: predicts $s\approx0.3$ vs $\approx1.8$ needed) | TODO: decide extend (retrain on real depth) or drop |
| Table of VO / EKF / loop-line metrics (six sequences, Sim(3)/SE(3)) | KEEP as TIP Table I | VERIFIED: 218 cells PASS from bundle (`experiments/reproduce_report.json`, after the 2026-12-23 bundle patch) |
| External comparison: ORB-SLAM3 stereo (one Town03 run), OpenVINS (120 s), ORB-SLAM3 mono-inertial incomplete, VINS-Fusion collapse | **REPLACE** with a systematic same-protocol comparison on public data | TODO: ORB-SLAM3, VINS-Fusion/Mono, OpenVINS, DROID-SLAM on KITTI odometry + EuRoC, ≥3 seeds |
| Four CARLA towns: single archived runs | ADD mean±std over ≥3–5 seeds + significance tests | PARTIAL: Town05 5 repeats + closed-loop Town01 6 repeats (paper Table IV) and Town03/Town10HD P2 repeats 4+4 (Table V, `experiments/multiseed_stats/`: scale branch −17.02±4.93 m 5/5 p=0.031; loop line vs EKF+scale +0.92±2.31 m p=0.78 → town loop margin not claimed; closed loop loop line 15.23±23.11 vs EKF 765.84±24.57 m, 6/6, p=0.0156; P2 Town10HD full vs EKF+scale −0.80±0.52 m 4/4 p=0.0625, Town03 +0.38±1.65 m p=0.44; the P2 batch ran with the depth-scale head active, so its EKF row is EKF+scale and the unscaled core is not listed). TODO: Town07 and real drives remain single runs |
| Ablation ladder on the four towns | KEEP / merge into the TIP ablation table | PARTIAL: pooling (mean/max/facade band) and the ORB gate ablated on the fixed candidate population (`experiments/ablation/`, paper Table VII): max pooling 0.452 vs mean 0.386 macro AP; ORB ≥0.30 gives 83.5%/94.0% on Town07, 3 matches on the median Town05 pair. TODO: ω_c sweep, trajectory-level ablation after refactor |
| "Trained once in simulation" (frozen DINOv2-S + DAv2, tiny MLP) | KEEP as complexity/runtime paragraph | DONE: `experiments/efficiency/` + paper Table VII (22.06 M frozen params, 31.93 GMAC/frame, 0.40 MMAC per verified candidate, verifier 1–2% of encoder, 88 MB + 1.5 kB/frame) |

## 3. Number verification against the frames-free bundle

Run: `experiments/reproduce_tip_numbers.py` (report: `experiments/reproduce_report.json`, 219 checks, after the 2026-12-23 bundle patch).

| Status | Count | Meaning |
|---|---|---|
| PASS | 218 | recomputed from the bundle, matches the frozen reference within tolerance |
| FAIL | 0 | — |
| SKIP | 1 | `closed_loop/terminal_pres2`: pre-S2 trajectory (`a_final/exp_trajectory_preS2.txt`) is not part of the frames-free bundle |
| KNOWN_GAP | 0 | `KNOWN_BUNDLE_GAPS` is empty |

Bundle patches (2026-12-23, details in `docs/REPRODUCE_TIP.md` §5):

1. **Town05 / NLM-fullsystem** — bundle `slam_results_scale_nlm/` replaced by the original
   full-system run (9 files, Sim(3) 18.07 m); the previous copy was the loop line (41.14 m).
2. **KITTI09** — dataset rebuilt from the 2026-12-01 re-run: root files, `slam_results`
   (untuned 384-d loop line, 37.40 m), `slam_results_p2ft_t94`, and the sensitivity runs
   `slam_results_sens09_{tau092,tau096,noloop}`.
3. **Reference fix** — `se3_metrics.json` KITTI09 drift cells had used the *estimated*
   path length as denominator (EKF 9.55 / 7.29, loop line 9.98 / 7.81; VO 206.46 / 232.89
   from an earlier dump). Re-derived with the manuscript definition (ground-truth path
   length): VO 18.00 / 20.31, EKF 8.05 / 6.14, loop line 8.73 / 6.84. RMSE / scale cells
   unchanged; nothing printed in the draft changes.
4. **Closed-loop block** now reads `a_final/trajectories.mat` (`exp_trajectory` = final,
   `imu_aided_traj` = EKF core, since `fusion_pose.txt` is absent) and
   `a_final/loop_constraint_events.mat`; gt_len 881.5 m, 10 000 frames, 36 events,
   terminal 55.92 / 842.54 m, RMSE 87.25 / 477.76 m and ratio 15.07 PASS.
5. **Manifest** regenerated over the patched tree: `bilm verify-manifest` → 1065 ok,
   0 bad, 0 missing (the pre-existing missing `code_snapshot/neuro/README_REPRODUCE.md`
   entry is dropped).

## 4. Repository-level changes on branch `tip`

Moved: `neuro/` → `legacy/neuro/` (KBS code, MATLAB reference implementation, KBS LaTeX).

Removed from `tip` (still on `hutb` / in history), because unrelated to the TIP paper or
licence-encumbered:

| Removed | Reason |
|---|---|
| `bip/` | CC-BY-NC 4.0 vendored third-party code |
| `brain_inspired_v2/`, `pedestrian_stereo_vio/` | unrelated modules; LICENSE = "provenance pending" |
| `pedestrians-scenarios/`, `pedestrians-video-2-carla/`, `carla-common/` | third-party submodule mirrors |
| `alphapose/`, `openpose/`, `walker/` | no license file; pose-estimation wrappers, unrelated |
| `docs/` (pptx), `main.py`, `docker-compose.yml`, `.gitmodules`, `.gitignore.swp` | old demo/assets |

Added: `bilm/`, `experiments/`, `tests/`, `paper/`, `docs/`, `pyproject.toml`,
`requirements.txt`, new `.gitignore`, new `README.md`.
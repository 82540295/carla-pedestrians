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
| Abstract numbers: closed-loop 765.84 m → 6.69 m; held-out 6.8% | 6.8% kept in abstract with a `\pending{}` note on bundle staleness (see §3); closed-loop number moved out of the abstract | TODO decide |

## 2. Claim → evidence fate

| KBS claim / evidence | TIP fate | Evidence status |
|---|---|---|
| Patch agreement separates true/false revisits: 17.2% / 11.1% vs 1.2–3.0% at cosine 0.9 | **PROMOTE** to contribution #1 (core image-analysis claim) | PARTIAL: sequence-level audit of the frozen descriptor on the released bundle added (paper Table III, `experiments/vpr_bench/`); external VPR benchmarks (Nordland, Oxford RobotCar, KITTI) still TODO; currently one audit on KBS data only |
| Frequency-domain fusion: $H_{\mathrm{LP}}+H_{\mathrm{HP}}=1$, crossover $\omega_c=10$ rad/s | **PROMOTE** to contribution #2 | TODO: full derivation, $\omega_c$ sweep ablation, real-VIO comparison |
| Dual-stream visual representation (ventral identity / dorsal structure) | KEEP as part of contributions #1–#2 | TODO: quantitative support (gating ablation) |
| Closed-loop benchmark: terminal drift 765.84 m → median 6.69 m, six repeated runs (Town01Turnaround) | DEMOTE to supplementary / one paragraph; call them "six repeated runs with fixed start pose", **not** "all six pairs" | TODO: reword; bundle cannot re-run it (see §3 SKIP) |
| Held-out KITTI 09: untuned gate lowers shape error by 6.8% (EKF 40.13 → loop line 37.40) | KEEP as evidence | **KNOWN_GAP**: bundle holds the pre-2026-12-01 run (loop line 42.37); re-export the regenerated artifact before submission |
| KITTI 07 loop line 18.45 m (in-sample fine-tuned embedding) | DEMOTE: in-sample bound only, not a main claim | TODO: reword table caption / text |
| Scale head (4.8k-param MLP, simulation-trained) | **DROP** from headline claims; stated as limitation §V (zero-shot transfer to KITTI fails: predicts $s\approx0.3$ vs $\approx1.8$ needed) | TODO: decide extend (retrain on real depth) or drop |
| Table of VO / EKF / loop-line metrics (six sequences, Sim(3)/SE(3)) | KEEP as TIP Table I | VERIFIED: 190 cells PASS from bundle (`experiments/reproduce_report.json`) |
| External comparison: ORB-SLAM3 stereo (one Town03 run), OpenVINS (120 s), ORB-SLAM3 mono-inertial incomplete, VINS-Fusion collapse | **REPLACE** with a systematic same-protocol comparison on public data | TODO: ORB-SLAM3, VINS-Fusion/Mono, OpenVINS, DROID-SLAM on KITTI odometry + EuRoC, ≥3 seeds |
| Four CARLA towns: single archived runs | ADD mean±std over ≥3–5 seeds + significance tests | PARTIAL: Town05 5 repeats + closed-loop Town01 6 repeats reported (paper Table IV, `experiments/multiseed_stats/`: scale branch −17.02±4.93 m 5/5 p=0.031; loop line vs EKF+scale +0.92±2.31 m p=0.78 → town loop margin not claimed; closed loop loop line 15.23±23.11 vs EKF 765.84±24.57 m, 6/6, p=0.0156). TODO: Town03/07/10HD and real drives remain single runs |
| Ablation ladder on the four towns | KEEP / merge into the TIP ablation table | TODO: re-run after refactor |
| "Trained once in simulation" (frozen DINOv2-S + DAv2, tiny MLP) | KEEP as complexity/runtime paragraph | TODO: runtime, FLOPs, parameter table |

## 3. Number verification against the frames-free bundle

Run: `experiments/reproduce_kbs_numbers.py` (report: `experiments/reproduce_report.json`, 216 checks).

| Status | Count | Meaning |
|---|---|---|
| PASS | 190 | recomputed from the bundle, matches the frozen reference within tolerance |
| FAIL | 0 | — |
| SKIP | 6 | closed-loop checks: bundle's `Town01Turnaround_IMU_Fusion/` lacks `fusion_pose.txt` and `a_final/exp_trajectory_preS2.txt` |
| KNOWN_GAP | 20 | bundle artifact is older/placeholder than the frozen reference (see below) |

KNOWN_GAP details (documented in `legacy/neuro/kbs/REPRODUCE.md`, "What the released asset bundle covers"):

1. **Town05 / NLM-fullsystem (5 fields)** — bundle `slam_results_scale_nlm/trajectories.mat`
   is a copy of the loop-line run (Sim(3) 41.14 m) while the reference value is 18.07 m.
   Fix: re-export the full-system trajectory artifact.
2. **KITTI09 / VO, EKF, NLM-loopline (15 fields)** — bundle holds the pre-2026-12-01 run;
   `se3_metrics.json` was regenerated from the raw drive on 2026-12-01 (row note). E.g.
   loop-line Sim(3): bundle 42.37 vs reference 37.40. Fix: re-export the regenerated run.

Bundle manifest (`bilm verify-manifest`): 1024 OK, 0 bad, **1 missing** —
`code_snapshot/neuro/README_REPRODUCE.md` is listed in `MANIFEST.sha256` but is absent
from the branch tree (pre-existing discrepancy in the released bundle).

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
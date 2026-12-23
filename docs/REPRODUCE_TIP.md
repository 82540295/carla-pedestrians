# REPRODUCE_TIP — how to verify the numbers in this workspace

The workspace uses the **frames-free reproduction bundle** released with the KBS
submission (235.7 MB, 1026 files). It is not committed to git; it lives on branch
`repro-assets-kbs` (path on that branch: `neuro/kbs/repro_assets/`, before the `neuro/`
→ `legacy/neuro/` move on `tip`). The local copy under `D:\bilm_tip\assets\repro_assets`
was patched on 2026-12-23 (see §5) and now has 1066 files / 243.5 MB.

> **The data no longer lives on this machine.** On 2026-12-23 the frames, the
> feature caches and the bundle were mirrored to the private Tencent Code group
> `tipshuju` (repos `shujuji`, `bilm-cache`, `bilm-assets`; 4.3 GB in total) and
> the local copies were deleted to free the disk. `tools/mirror/README.md` has the
> three clone commands, the checksum-verified cache restore, and the reason the
> cache is stored in 90 MiB parts. Everything below still applies once the
> mirrors are cloned back.

## 1. Get the bundle

From a clone of this repository (works on Windows without filename-encoding issues):

```powershell
New-Item -ItemType Directory -Force D:\bilm_tip\assets | Out-Null
git archive --format=zip origin/repro-assets-kbs neuro/kbs/repro_assets -o D:\bilm_tip\assets\repro_bundle.zip
Expand-Archive D:\bilm_tip\assets\repro_bundle.zip -DestinationPath D:\bilm_tip\assets\_extract
Move-Item D:\bilm_tip\assets\_extract\neuro\kbs\repro_assets D:\bilm_tip\assets\repro_assets
```

Then `BUNDLE = D:\bilm_tip\assets\repro_assets` contains:

```
MANIFEST.sha256                 sha256 of the bundle files (regenerated after the 2026-12-23 patch)
datasets/<Seq>Data_IMU_Fusion/  ground_truth.txt, fusion_pose.txt, visual_odometry.txt,
                                aligned_imu.txt, slam_results{,_scale_nlm,_orbonly}/, ...
baselines/_p11_backup_20261014/ EKF+scale trajectories (fp_head030.txt) and baseline runs
code_snapshot/, figures/, models/, manifest.json
```

## 2. Environment and commands

Requires Python ≥ 3.9 with `numpy`, `pandas`, `scipy` (`pip install -r requirements.txt`).
All commands below were run here with CPython 3.12 on Windows.

```powershell
# unit tests (36)
python -m unittest discover -s tests -v

# manifest (1065 ok, 0 bad, 0 missing)
python -m bilm verify-manifest D:\bilm_tip\assets\repro_assets

# one sequence, quick look
python -m bilm evaluate --sequence-dir D:\bilm_tip\assets\repro_assets\datasets\Town05Data_IMU_Fusion

# full reproduction check (report written to experiments/reproduce_report.json)
python experiments\reproduce_kbs_numbers.py `
    --data-root  D:\bilm_tip\assets\repro_assets\datasets `
    --backup-root D:\bilm_tip\assets\repro_assets\baselines\_p11_backup_20261014 `
    --json experiments\reproduce_report.json
```

Expected last line: `summary: PASS 218  FAIL 0  SKIP 1  KNOWN_GAP 0` (exit code 0).

## 3. What the report means

`experiments/reproduce_kbs_numbers.py` re-checks 219 cells against
`experiments/reference/expected_values.json` and `se3_metrics.json`:

| Status | Count | Meaning |
|---|---|---|
| PASS | 218 | recomputed from bundle trajectories; matches the frozen reference (tolerance 0.011 m for ATE/drift, 0.0011 for fitted scale, 0.5 m for GT length) |
| FAIL | 0 | unexpected mismatch |
| SKIP | 1 | `closed_loop/terminal_pres2`: the pre-S2 trajectory (`a_final/exp_trajectory_preS2.txt`) is not part of the frames-free bundle |
| KNOWN_GAP | 0 | — (`KNOWN_BUNDLE_GAPS` is now empty; every mismatch would be a FAIL) |

Closed-loop block (Town01 turnaround, `expected_values.json -> closed_loop`): the
bundle stores the final loop line as `a_final/trajectories.mat:exp_trajectory`
(terminal 55.92 m, RMSE 87.25 m), the EKF core as `imu_aided_traj` of the same file
(842.54 m / 477.76 m; `fusion_pose.txt` is absent) and the 36 accepted events as
`a_final/loop_constraint_events.mat`. Ground-truth length (881.5 m), frame count
(10 000), events (36), terminal/RMSE of final and EKF and the 15.07 ratio all PASS;
only `terminal_pres2` (565.31 m) SKIPs.

## 4. What is verified by this workspace's code path

The checks are implemented independently in `bilm.metrics` / `bilm.geometry` /
`bilm.seqio` (Umeyama Sim(3) and Kabsch SE(3) alignment, ATE RMSE, terminal drift) and
unit-tested on synthetic trajectories (`tests/`). The legacy check script
`legacy/neuro/kbs/run_all_checks.py` was also run against the 2026-12-14 export of the
bundle (before the patch) and agreed on the same cells (its 2 FAILs are the Town05
Ours / EKF+scale carried cells; its 11 SKIPs include the closed-loop cells).

## 5. Bundle patches (2026-12-23)

Two datasets in the local bundle were stale w.r.t. the frozen reference. Both were
restored from the original run tree `D:\openhutb\carla-pedestrians\neuro\data\01_NeuroSLAM_Datasets\`
(the same artifacts `legacy/neuro/kbs/export_repro_bundle.py --src <runs>` exports):

| Dataset | Before | After (from run tree) |
|---|---|---|
| `Town05Data_IMU_Fusion/slam_results_scale_nlm/` | copy of the loop-line run (Sim(3) 41.14 m) | the real full-system run (`trajectories.mat` + 8 side files, 9 files; Sim(3) 18.07 m, SE(3) 32.67 m, scale 1.5069) |
| `KITTI09Data_IMU_Fusion/` | pre-2026-12-01 run (loop line 42.37 m) | 2026-12-01 regenerated run: 4 root files (`ground_truth`, `visual_odometry`, `fusion_pose`, `aligned_imu`), `slam_results/` (= `slam_results_p2ft_t94_zs`, untuned 384-d loop line, 37.40 m) + `pr_dinov2s.npy`, `pr_embeddings.mat`, `pr_embeddings_ft.mat`, `slam_results_p2ft_t94/` (fine-tuned head), and the KITTI09 sensitivity runs `slam_results_sens09_tau092/`, `slam_results_sens09_tau096/`, `slam_results_sens09_noloop/`; stale `pr_dinov2s_ft.npy` removed |

Consequences:

- `MANIFEST.sha256` regenerated over the patched tree: 1065 entries,
  `bilm verify-manifest` → `ok=1065 bad=0 missing=0`. (The pre-existing missing entry
  `code_snapshot/neuro/README_REPRODUCE.md` is no longer listed.)
- `experiments/reference/se3_metrics.json` KITTI09 row: the six drift cells had been
  stored with the **estimated** path length as denominator (EKF 9.55 / 7.29, loop line
  9.98 / 7.81; the VO cells 206.46 / 232.89 came from an earlier VO dump and fit no
  current trajectory). They were re-derived on 2026-12-23 with the manuscript
  definition, terminal error / **ground-truth** path length: VO 18.00 / 20.31, EKF
  8.05 / 6.14, loop line 8.73 / 6.84. RMSE and fitted-scale cells were already right
  and are unchanged; no number printed in `paper/bilm_tip.tex` changes (Table II shows
  RMSE only). The row `note` records this.
- The KITTI09 Sim(3) RMSE now checks as reference: VO 207.83, EKF 40.13, loop line
  37.40 (6.8% below EKF) — the "held-out KITTI09" claim of the draft is reproducible
  from the bundle.
- The replaced bundle copies are kept outside the bundle at
  `D:\bilm_tip\assets\_prepatch_backup_20261223\` (Town05 `slam_results_scale_nlm` and
  the old KITTI09 tree, 28 files) for diffing.
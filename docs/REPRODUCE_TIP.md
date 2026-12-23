# REPRODUCE_TIP — how to verify the numbers in this workspace

The workspace uses the **frames-free reproduction bundle** released with the KBS
submission (235.7 MB, 1026 files). It is not committed to git; it lives on branch
`repro-assets-kbs` (path on that branch: `neuro/kbs/repro_assets/`, before the `neuro/`
→ `legacy/neuro/` move on `tip`).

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
MANIFEST.sha256                 sha256 of the bundle files (see §3 for the one missing entry)
datasets/<Seq>Data_IMU_Fusion/  ground_truth.txt, fusion_pose.txt, visual_odometry.txt,
                                aligned_imu.txt, slam_results{,_scale_nlm,_orbonly}/, ...
baselines/_p11_backup_20261014/ EKF+scale trajectories (fp_head030.txt) and baseline runs
code_snapshot/, figures/, models/, manifest.json
```

## 2. Environment and commands

Requires Python ≥ 3.9 with `numpy`, `pandas`, `scipy` (`pip install -r requirements.txt`).
All commands below were run here with CPython 3.12 on Windows.

```powershell
# unit tests (22)
python -m unittest discover -s tests -v

# manifest (1024 ok, 0 bad, 1 missing — see §3)
python -m bilm verify-manifest D:\bilm_tip\assets\repro_assets

# one sequence, quick look
python -m bilm evaluate --sequence-dir D:\bilm_tip\assets\repro_assets\datasets\Town05Data_IMU_Fusion

# full reproduction check (report written to experiments/reproduce_report.json)
python experiments\reproduce_kbs_numbers.py `
    --data-root  D:\bilm_tip\assets\repro_assets\datasets `
    --backup-root D:\bilm_tip\assets\repro_assets\baselines\_p11_backup_20261014 `
    --json experiments\reproduce_report.json
```

Expected last line: `summary: PASS 190  FAIL 0  SKIP 6  KNOWN_GAP 20` (exit code 0).

## 3. What the report means

`experiments/reproduce_kbs_numbers.py` re-checks 216 cells against
`experiments/reference/expected_values.json` and `se3_metrics.json`:

| Status | Count | Meaning |
|---|---|---|
| PASS | 190 | recomputed from bundle trajectories; matches the frozen reference (tolerance 0.011 m for ATE/drift, 0.0011 for fitted scale, 0.5 m for GT length) |
| FAIL | 0 | unexpected mismatch |
| SKIP | 6 | closed-loop benchmark cells: the bundle's `Town01Turnaround_IMU_Fusion/` lacks `fusion_pose.txt` and `a_final/exp_trajectory_preS2.txt`, so these cannot be computed |
| KNOWN_GAP | 20 | documented bundle staleness vs the frozen reference — listed below |

KNOWN_GAP cells (all other mismatches would be FAIL):

- **Town05 / NLM-fullsystem** (5 fields): `slam_results_scale_nlm/trajectories.mat` in the
  bundle is a copy of the loop-line run (Sim(3) RMSE 41.14 m) whereas the reference value
  is 18.07 m. The full-system artifact was not exported into the bundle
  (`legacy/neuro/kbs/REPRODUCE.md`, "What the released asset bundle covers").
- **KITTI09 / VO, EKF, NLM-loopline** (15 fields): the bundle holds the pre-2026-12-01 run;
  the reference row of `se3_metrics.json` was regenerated from the raw drive on
  2026-12-01 (row note). Example: loop-line Sim(3) 42.37 (bundle) vs 37.40 (reference).

Manifest discrepancy (pre-existing in the released bundle): `MANIFEST.sha256` lists
`code_snapshot/neuro/README_REPRODUCE.md`, which is not present in the branch tree.
`bilm verify-manifest` therefore reports `ok=1024 bad=0 missing=1`.

## 4. What is verified by this workspaces' code path

The checks are implemented independently in `bilm.metrics` / `bilm.geometry` /
`bilm.seqio` (Umeyama Sim(3) and Kabsch SE(3) alignment, ATE RMSE, terminal drift) and
unit-tested on synthetic trajectories (`tests/`). The legacy check script
`legacy/neuro/kbs/run_all_checks.py` was also run against the same bundle and agrees on
the same cells (its 2 FAILs are the Town05 Ours/EKF+scale carried cells; its 11 SKIPs
include the closed-loop cells).
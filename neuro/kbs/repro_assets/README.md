# Reproducibility assets (frames-free bundle)

This branch carries the frames-free reproducibility bundle for the manuscript
**NeuroLocMap: Brain-Inspired 4-DoF Localization-Mapping with Hippocampal–Entorhinal
Spatial Representations** (submitted to *Knowledge-Based Systems*).

Code and paper sources live on the tagged submission snapshot in the same repository:

```
tag      kbs-submission-20261211
guide    neuro/kbs/REPRODUCE.md
```

## What is here

`neuro/kbs/repro_assets/` — the small bundle (about 235 MB, 1024 files):

| folder | content |
|---|---|
| `datasets/` | six evaluation sequences (KITTI 07, KITTI 09, Town03, Town05, Town07, Town10HD): ground-truth poses, IMU records, EKF and VO trajectories, and the loop-line / ablation trajectory sets |
| `baselines/` | KITTI 07 and KITTI 09 baseline records (`_p11_backup_20261014`, EKF+scale inputs) |
| `models/` | `pr_head.pt`, `pr_scale_head.pt` |
| `metrics/`, `drift_bound_audit/` | checked-in metric records (single source for the printed numbers) |
| `measured_trajectories/` | closed-loop benchmark trajectories |
| `code_snapshot/` | source snapshot that produced the numbers |
| `figures/` | figure sources as compiled |

## What is deliberately absent

The 22 771 PNG frames (1.43 GB) that make the full bundle 1.66 GB are **not** in this
branch. The full bundle, including raw frames, is available from the corresponding
author on reasonable request. Nothing else was dropped: every non-image file of the
full bundle is present here.

`MANIFEST.sha256` lists only the files shipped on this branch, so `sha256sum -c
MANIFEST.sha256` passes as-is. The complete bundle manifest (all 23 794 entries,
frames included) is kept as `MANIFEST_full_bundle.sha256` for reference and will
report missing entries for the frames.

## How to use it

```bash
git clone --branch repro-assets-kbs --single-branch \
    https://github.com/82540295/carla-pedestrians
cd carla-pedestrians/neuro/kbs/repro_assets
sha256sum -c MANIFEST.sha256

# from a checkout of the tagged code
NLM_DATA_ROOT=<...>/neuro/kbs/repro_assets/datasets \
NLM_BACKUP_ROOT=<...>/neuro/kbs/repro_assets/baselines/_p11_backup_20261014 \
python3 neuro/kbs/se3_metrics.py
```

What reproduces from this bundle is documented in `REPRODUCE.md`, section
"What the released asset bundle covers": the `EKF` and `VO` columns and the
untuned loop-line cells are recomputed cell by cell; `Ours`, `EKF+scale` and
`ORB-only` on the CARLA sets are carried values whose artifacts the full run tree
provides through `export_repro_bundle.py`.

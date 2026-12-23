# `fig/` assets for `bilm_tip.tex`

Four PDFs are compiled into the TIP manuscript; everything else in this
directory is carried over from the KBS submission and is not referenced.

## Referenced by `bilm_tip.tex`

| Label | File | Source |
|---|---|---|
| `fig:framework` | `2_framework.pdf` | method schematic, carried over from the KBS bundle |
| `fig:fusion` | `imu_visual_complementary_fusion.pdf` | frequency-domain fusion schematic, carried over |
| `fig:patch` | `patch_agreement.pdf` | per-patch cosine maps of two true and two false edges (KBS Fig. 4) |
| `fig:patchpr` | `fig_pr_patch.pdf` | **generated** by `experiments/patch_verify/run_patch_verify.py` (`--fig`) |

## Regenerating `fig_pr_patch.pdf`

```bash
python experiments/patch_verify/run_patch_verify.py \
    --frames-root <frames>/datasets --model <dinov2-small> \
    --json experiments/patch_verify/results_patch_verify.json \
    --md experiments/patch_verify/PR_PATCH.md \
    --fig experiments/patch_verify/fig_pr_patch.pdf
cp experiments/patch_verify/fig_pr_patch.pdf paper/fig/fig_pr_patch.pdf
```

Panel (a) is the median patch agreement of true loop edges binned by
ground-truth residual; panel (b) is the precision of the deployed cosine gate
and of the same gate with the patch term added. Numbers in Table III of the
manuscript come from the same JSON.

## Not compiled

- `1_abstract.pdf` — graphical-abstract candidate, uploaded separately.
- `ekf_curve_*.pdf`, `vt_growth_all_datasets.pdf`, `performance_summary.pdf`,
  `representative_performance.pdf`, `ablation_unified.pdf`,
  `3d_grid_cell_network.pdf`, `KITTI_07_input_output_visualization.pdf`,
  `loop_residual.pdf`, `mono_inertial_subfig.pdf` — KBS-era figures, kept for
  provenance.
- Drawing sources (`.pptx`) are git-ignored; the PDFs above are the shipped
  artefacts.
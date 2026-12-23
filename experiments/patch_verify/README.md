# `experiments/patch_verify` — patch-agreement verifier over a candidate population

The KBS manuscript reports the per-patch agreement statistic (Eq. 1) on five
hand-picked loop edges: two true edges at 17.2% / 11.1% and three false ones at
1.2–3.0%. This experiment replaces the anecdote with a population and turns the
statistic into a scored verifier.

## Protocol

| step | choice |
|---|---|
| frames | released PNGs of each sequence, every `--stride` frames (default 5) |
| encoder | DINOv2-S ViT-S/14, input 518×392 → 28×37 = 1036 patch tokens, CLS dropped |
| candidates | per query, the 10 nearest frames by pooled cosine with GT arc separation ≥ 50 m and \|Δψ\| ≤ 60° (EKF heading) |
| positive | ground-truth distance of the pair < 10 m |
| scores | pooled cosine (what the gate thresholds), patch agreement at 0.9, patch cosine p90, and the cascade "cosine ≥ 0.94 then patch ≥ τ" |

The streak gate cannot be evaluated on strided frames, so the population is a
superset of what the deployed conjunction sees.

## Files

| file | content |
|---|---|
| `run_patch_verify.py` | the whole experiment; caches per-frame patch tokens under `--cache-dir` |
| `results_patch_verify.json` | AP, PR curve points, operating points, residual profile, per-pair statistics |
| `PR_PATCH.md` | markdown tables (AP, shortlist re-ranking, operating points, score separation, residual profile, re-encoding check) |
| `fig_pr_patch.pdf` | the manuscript figure (also copied to `paper/fig/`) |
| `pairs/<seq>.csv` | every scored pair: query, candidate, residual, cosine, label, agreement, p90, mean |

`bilm.stats.pr_curve` / `bilm.stats.average_precision` implement the step-wise
PR curve and AP used here (unit-tested in `tests/test_stats.py`).

## Run

```bash
python experiments/patch_verify/run_patch_verify.py \
    --frames-root D:/NLM_2026/data_1128/NLM_Repro_Assets_20261128/datasets \
    --bundle-root D:/bilm_tip/assets/repro_assets/datasets \
    --model D:/NLM_2026/dinov2-small \
    --topk 10 --radius 10
```

CPU-only: 3 221 frames at ~0.12 s/frame (first run), then cached.

## Result (2026-12-23)

- Re-encoding reproduces the shipped `pr_dinov2s.npy` embeddings to a cosine of
  **1.00000** on all four sequences, so the patch tokens are consistent with the
  descriptor the gate thresholds.
- Population: **32 210 pairs, 806 true edges** (Town05 155, Town03 0, Town07 548,
  KITTI 07 103).
- Average precision: pooled cosine 0.382 vs patch agreement 0.058 pooled over the
  four sequences; per sequence Town07 0.909 / 0.837, KITTI 07 0.241 / 0.217,
  Town05 0.008 / 0.008. **The patch term is not a better retrieval score.**
- Mechanism: median agreement of true edges decays with the residual —
  34.9% (<1 m), 34.5% (1–2 m), 24.7% (2–3 m), 18.4% (3–5 m), **3.7% (5–10 m)**,
  and 329 of the 806 true edges live in the last bin. The 17.2% / 11.1% of the
  KBS figure are the two near edges, i.e. the top of this curve.
- As a second stage it works as a precision filter: on Town07 the deployed
  cosine gate accepts 1 856 candidates with 529 true (precision 28.5%, recall
  96.5%); adding patch ≥ 0.10 leaves 1 047 candidates and 510 true edges
  (precision 48.7%, recall 93.1%), 0.15 gives 61.4% / 87.4%, 0.20 gives
  83.6% / 76.5%. On KITTI 07 the same threshold costs too much recall
  (33.0% → 11.7%) because the retrace runs 5–10 m off the original pass.
  On Town05 no true edge reaches cosine 0.94, so no downstream verifier can
  recover them.

## Reproduce the manuscript numbers

The JSON is the source of Table III and Fig. 4 of `paper/bilm_tip.tex`;
`PR_PATCH.md` holds the same numbers in tables.
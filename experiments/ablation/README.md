# `experiments/ablation` — pooling and the ORB gate on the fixed candidate population

Two components of the verifier are ablated on the pairs already scored by
`experiments/patch_verify`: the pooling rule of the frozen descriptor and the
geometric (ORB inlier) gate. The candidate set is held fixed — the mean-pooled
top-10 shortlist — so that a difference is attributable to the score under
test, not to a different gallery.

## Run

```bash
python experiments/ablation/run_ablation.py
```

Reads `experiments/patch_verify/pairs/*.csv` and the cached patch tokens under
`--patch-cache` (produced by `run_patch_verify.py`), writes
`results_ablation.json` and `ABLATION.md`.

## What is computed

| ablation | score | note |
|---|---|---|
| pooling | cosine of the mean / max / facade-band (rows 8–19 of 28) pooled grid | the last one is the band the KBS probe found most discriminative |
| patch term | share of patch pairs above cosine 0.9 (from the pairs CSV) | the deployed verifier |
| ORB gate | ratio-tested BF match + RANSAC homography inlier share, threshold 0.30 | the deployed geometric gate |

AP follows `bilm.stats.average_precision`; the aggregate is the **macro** mean
over the sequences with true edges, because AP is a within-sequence ranking
statistic and concatenating a CARLA cosine with a KITTI one ranks across
domains.

## Result (2026-12-23)

| score | Town05 | Town07 | KITTI 07 | macro |
|---|---:|---:|---:|---:|
| mean pooling | 0.008 | 0.909 | 0.241 | 0.386 |
| max pooling | 0.010 | 0.971 | 0.375 | 0.452 |
| facade band | 0.009 | 0.914 | 0.248 | 0.390 |
| patch agreement | 0.008 | 0.837 | 0.217 | 0.354 |

ORB inlier ≥ 0.30: Town05 precision 0.7% / recall 3.9% (median 3 matches),
Town07 83.5% / 94.0%, KITTI 07 10.1% / 96.1%.

- Pooling is not neutral: max pooling gains +0.06 macro AP over the deployed
  mean pooling, driven by KITTI 07 (+0.13). The deployed descriptor is frozen
  at mean pooling because that is what produced the trajectory numbers;
  changing it is out of scope here and is flagged as a free parameter.
- The ORB gate is the stronger verifier where it fires (Town07 83.5% precision
  at 94.0% recall) and fails on low texture/resolution (Town05: 3 matches on
  the median pair; KITTI 07: high recall, 10% precision). The two verifiers
  fail in opposite directions.
# External descriptor comparison

All descriptors are L2-normalised; scoring is cosine. Every descriptor sees the same frames, so differences are descriptor quality, not protocol.


## nordland

gallery `spring` (600) vs query `fall` (600), tolerance +/-2 places.

| descriptor | dim | R@1 | R@5 | R@10 |
|---|---:|---:|---:|---:|
| dinov2s | 384 | 62.5% | 78.3% | 84.7% |

Verification stage on the DINOv2-S top-10 shortlist (6000 candidates, 1848 positive):

| operating point | accepted | true | precision | recall |
|---|---:|---:|---:|---:|
| cos>=0.9 | 4460 | 1545 | 34.6% | 83.6% |
| cos>=0.9+patch>=0.1 | 1962 | 990 | 50.5% | 53.6% |
| cos>=0.9+patch>=0.15 | 1130 | 418 | 37.0% | 22.6% |
| cos>=0.9+patch>=0.2 | 792 | 187 | 23.6% | 10.1% |
| cos>=0.94 | 154 | 123 | 79.9% | 6.7% |
| cos>=0.94+patch>=0.1 | 133 | 114 | 85.7% | 6.2% |
| cos>=0.94+patch>=0.15 | 78 | 64 | 82.0% | 3.5% |
| cos>=0.94+patch>=0.2 | 44 | 35 | 79.5% | 1.9% |

Median patch agreement by place residual:

| places apart | n | median agreement |
|---|---:|---:|
| 0-1 | 458 | 15.7% |
| 1-2 | 776 | 10.4% |
| 2-3 | 614 | 8.6% |
| 3-5 | 825 | 7.5% |
| 5-10 | 747 | 6.8% |
| 10-+ | 2580 | 3.9% |

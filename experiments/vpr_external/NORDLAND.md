# External descriptor comparison

All descriptors are L2-normalised; scoring is cosine. Every descriptor sees the same frames, so differences are descriptor quality, not protocol.


## nordland

gallery `spring` (600) vs query `fall` (600), tolerance +/-2 places.

| descriptor | dim | R@1 | R@5 | R@10 |
|---|---:|---:|---:|---:|
| dinov2s | 384 | 62.5% | 78.3% | 84.7% |
| dinov2vlad | 12288 | 73.7% | 85.2% | 88.8% |
| cosplace | 2048 | 79.8% | 88.2% | 89.7% |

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

Verification stage on the the dinov2vlad top-10 shortlist (6000 candidates, 2084 positive):

| operating point | accepted | true | precision | recall |
|---|---:|---:|---:|---:|
| cos>=0.9 | 4991 | 1958 | 39.2% | 94.0% |
| cos>=0.9+patch>=0.1 | 2065 | 1123 | 54.4% | 53.9% |
| cos>=0.9+patch>=0.15 | 1177 | 448 | 38.1% | 21.5% |
| cos>=0.9+patch>=0.2 | 800 | 204 | 25.5% | 9.8% |
| cos>=0.94 | 103 | 71 | 68.9% | 3.4% |
| cos>=0.94+patch>=0.1 | 81 | 61 | 75.3% | 2.9% |
| cos>=0.94+patch>=0.15 | 65 | 52 | 80.0% | 2.5% |
| cos>=0.94+patch>=0.2 | 34 | 32 | 94.1% | 1.5% |

Verification stage on the the cosplace top-10 shortlist (6000 candidates, 2311 positive):

| operating point | accepted | true | precision | recall |
|---|---:|---:|---:|---:|
| cos>=0.9 | 157 | 42 | 26.8% | 1.8% |
| cos>=0.9+patch>=0.1 | 95 | 35 | 36.8% | 1.5% |
| cos>=0.9+patch>=0.15 | 53 | 30 | 56.6% | 1.3% |
| cos>=0.9+patch>=0.2 | 24 | 20 | 83.3% | 0.9% |
| cos>=0.94 | 101 | 15 | 14.8% | 0.7% |
| cos>=0.94+patch>=0.1 | 66 | 11 | 16.7% | 0.5% |
| cos>=0.94+patch>=0.15 | 29 | 8 | 27.6% | 0.4% |
| cos>=0.94+patch>=0.2 | 7 | 3 | 42.9% | 0.1% |

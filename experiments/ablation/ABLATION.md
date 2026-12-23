# Ablations on the candidate population

Fixed candidate set (mean-pooled top-10 shortlist of `experiments/patch_verify`), so the only thing that changes is the score.

## 1. Descriptor pooling (average precision)

| Sequence | Pairs | Positives | mean | max | mid band | patch |
|---|---:|---:|---:|---:|---:|---:|
| Town05 | 10000 | 155 | 0.008 | 0.010 | 0.009 | 0.008 |
| Town03 | 10000 | 0 | – | – | – | – |
| Town07 | 10000 | 548 | 0.909 | 0.971 | 0.914 | 0.837 |
| KITTI07 | 2210 | 103 | 0.241 | 0.375 | 0.248 | 0.217 |
| **macro** | – | – | 0.386 | 0.452 | 0.390 | 0.354 |

macro = mean AP over the sequences with at least one true edge (Town05, Town07,
KITTI 07); AP is a within-sequence ranking statistic, so sequences are not pooled.
Patch agreement over the same population: macro AP 0.354.

## 2. ORB inlier gate

| Sequence | median matches | AP inlier share | accepted at 0.30 | TP | precision | recall |
|---|---:|---:|---:|---:|---:|---:|
| Town05 | 3 | 0.000 | 843 | 6 | 0.007 | 0.039 |
| Town03 | 3 | – | 3295 | 0 | 0.000 | – |
| Town07 | 2 | 0.872 | 617 | 515 | 0.835 | 0.940 |
| KITTI07 | 7 | 0.236 | 985 | 99 | 0.101 | 0.961 |
| **all** | – | – | 5740 | 620 | 0.108 | 0.769 |

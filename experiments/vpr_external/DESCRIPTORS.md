# External descriptor comparison

All descriptors are L2-normalised; scoring is cosine. Every descriptor sees the same frames, so differences are descriptor quality, not protocol.


## sequences

| sequence | frames | descriptor | dim | R@1 | R@5 | R@10 |
|---|---:|---|---:|---:|---:|---:|
| Town05 | 1000 | dinov2s | 384 | 0.0% | 8.0% | 56.0% |
| Town05 | 1000 | cosplace | 2048 | 0.0% | 8.0% | 12.0% |
| Town05 | 1000 | eigenplaces | 2048 | 92.0% | 92.0% | 92.0% |
| Town03 | 1000 | dinov2s | 384 | 0.0% | 0.0% | 0.0% |
| Town03 | 1000 | cosplace | 2048 | 33.3% | 50.0% | 66.7% |
| Town03 | 1000 | eigenplaces | 2048 | 0.0% | 33.3% | 50.0% |
| Town07 | 1000 | dinov2s | 384 | 63.2% | 72.4% | 90.8% |
| Town07 | 1000 | cosplace | 2048 | 67.1% | 96.0% | 96.0% |
| Town07 | 1000 | eigenplaces | 2048 | 93.4% | 97.4% | 98.7% |
| Town10HD | 1000 | dinov2s | 384 | nan% | nan% | nan% |
| Town10HD | 1000 | cosplace | 2048 | nan% | nan% | nan% |
| Town10HD | 1000 | eigenplaces | 2048 | nan% | nan% | nan% |
| KITTI07 | 221 | dinov2s | 384 | 62.5% | 75.0% | 75.0% |
| KITTI07 | 221 | cosplace | 2048 | 100.0% | 100.0% | 100.0% |
| KITTI07 | 221 | eigenplaces | 2048 | 100.0% | 100.0% | 100.0% |
| KITTI09 | 319 | dinov2s | 384 | 100.0% | 100.0% | 100.0% |
| KITTI09 | 319 | cosplace | 2048 | 100.0% | 100.0% | 100.0% |
| KITTI09 | 319 | eigenplaces | 2048 | 100.0% | 100.0% | 100.0% |

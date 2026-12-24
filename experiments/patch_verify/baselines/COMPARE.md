# Verification on identical candidate pairs

| sequence | pairs | pos | AP cos | AP patch | AP p90 | AP SG inliers | AP SG ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Town05 | 10000 | 155 | 0.0083 | 0.0082 | 0.0079 | 0.0974 | 0.1251 |
| Town07 | 10000 | 548 | 0.9087 | 0.8365 | 0.8286 | 0.9305 | 0.6494 |
| KITTI07 | 2210 | 103 | 0.2409 | 0.2172 | 0.2017 | 0.9208 | 0.8842 |
| **macro** | | | **0.386** | **0.354** | **0.3461** | **0.6496** | **0.5529** |

SuperGlue: SuperPoint(1024) + SuperGlue outdoor, 640 px long side, USAC_MAGSAC fundamental matrix, 1.5 px, 1000 iterations.

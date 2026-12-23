# Cost of the loop-verification path (CPU, one host)

Host: Windows-11-10.0.26200-SP0; Intel64 Family 6 Model 183 Stepping 1, GenuineIntel; torch threads 24; CPU only; the torch build on this host has no CUDA.

## Descriptor

| quantity | value |
|---|---|
| parameters | 22.06 M |
| tokens at 518x392 | 1037 (incl. CLS) |
| MACs | 31.93 GMAC |
| FLOPs | 63.86 GFLOP |
| latency, batch 1 | 177.8 ms/frame |
| latency, batch 8 | 1059.1 ms per batch (132.4 ms/frame) |

## Verifier per candidate

Patch grids are 28x37x384 (518x392 input); the ORB numbers use the raw 160x120 CARLA PNGs of the sequence, 136 and 226 keypoints on the two frames.

| step | MACs | latency |
|---|---:|---:|
| patch agreement (1036 x 384) | 0.398 MMAC | 4.20 ms |
| ORB match + ratio test | -- | 0.06 ms |
| pooled retrieval, 5000-frame gallery | 1.92 MMAC | 0.37 ms |

## Amortised per frame

| quantity | value |
|---|---|
| candidates accepted by the cosine gate per frame | 0.471 |
| verifier cost per frame | 2.01 ms |
| total, batch 1 | 179.76 ms/frame |
| total, batch 8 | 134.40 ms/frame |

# Gate transfer: same verifier on 3 candidate populations

Top-10 shortlist per query from dinov2s, cosplace, eigenplaces, same frames, same 50 m / 10 m protocol. AP is within-sequence, so it is read per row; the sequence means cover the sequences with true edges.

| sequence | retriever | queries | shortlist R@10 | AP cos | AP patch | AP cascade |
|---|---|---:|---:|---:|---:|---:|
| Town05 | dinov2s | 1000 | 62.0% | 0.008 | 0.008 | 0.008 |
| Town05 | cosplace | 1000 | 45.1% | 0.004 | 0.004 | 0.004 |
| Town05 | eigenplaces | 1000 | 97.2% | 0.372 | 0.028 | 0.028 |
| Town03 | dinov2s | 1000 | 0.0% | nan | nan | nan |
| Town03 | cosplace | 1000 | 0.0% | nan | nan | nan |
| Town03 | eigenplaces | 1000 | 0.0% | nan | nan | nan |
| Town07 | dinov2s | 1000 | 53.5% | 0.909 | 0.837 | 0.846 |
| Town07 | cosplace | 1000 | 55.6% | 0.971 | 0.871 | 0.916 |
| Town07 | eigenplaces | 1000 | 95.1% | 0.734 | 0.649 | 0.702 |
| KITTI07 | dinov2s | 221 | 84.6% | 0.252 | 0.226 | 0.228 |
| KITTI07 | cosplace | 221 | 96.2% | 0.588 | 0.194 | 0.234 |
| KITTI07 | eigenplaces | 221 | 100.0% | 0.583 | 0.183 | 0.229 |

## Operating points


### Town05 / dinov2s (10000 pairs, 155 true)

| gate | accepted | true | precision | recall |
|---|---:|---:|---:|---:|
| cos>=0.9 | 7776 | 1 | 0.0% | 0.7% |
| cos>=0.9+patch>=0.1 | 7056 | 1 | 0.0% | 0.7% |
| cos>=0.9+patch>=0.15 | 6159 | 1 | 0.0% | 0.7% |
| cos>=0.9+patch>=0.2 | 4195 | 0 | 0.0% | 0.0% |
| cos>=0.94 | 2213 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.1 | 2183 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.15 | 2058 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.2 | 1797 | 0 | 0.0% | 0.0% |

### Town05 / cosplace (10000 pairs, 76 true)

| gate | accepted | true | precision | recall |
|---|---:|---:|---:|---:|
| cos>=0.9 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.9+patch>=0.1 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.9+patch>=0.15 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.9+patch>=0.2 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.1 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.15 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.2 | 0 | 0 | 0.0% | 0.0% |

### Town05 / eigenplaces (10000 pairs, 517 true)

| gate | accepted | true | precision | recall |
|---|---:|---:|---:|---:|
| cos>=0.9 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.9+patch>=0.1 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.9+patch>=0.15 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.9+patch>=0.2 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.1 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.15 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.2 | 0 | 0 | 0.0% | 0.0% |

### Town03 / dinov2s (10000 pairs, 0 true)

| gate | accepted | true | precision | recall |
|---|---:|---:|---:|---:|
| cos>=0.9 | 5153 | 0 | 0.0% | 0.0% |
| cos>=0.9+patch>=0.1 | 3105 | 0 | 0.0% | 0.0% |
| cos>=0.9+patch>=0.15 | 2398 | 0 | 0.0% | 0.0% |
| cos>=0.9+patch>=0.2 | 1802 | 0 | 0.0% | 0.0% |
| cos>=0.94 | 3412 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.1 | 2863 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.15 | 2325 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.2 | 1798 | 0 | 0.0% | 0.0% |

### Town03 / cosplace (10000 pairs, 0 true)

| gate | accepted | true | precision | recall |
|---|---:|---:|---:|---:|
| cos>=0.9 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.9+patch>=0.1 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.9+patch>=0.15 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.9+patch>=0.2 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.1 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.15 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.2 | 0 | 0 | 0.0% | 0.0% |

### Town03 / eigenplaces (10000 pairs, 0 true)

| gate | accepted | true | precision | recall |
|---|---:|---:|---:|---:|
| cos>=0.9 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.9+patch>=0.1 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.9+patch>=0.15 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.9+patch>=0.2 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.1 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.15 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.2 | 0 | 0 | 0.0% | 0.0% |

### Town07 / dinov2s (10000 pairs, 548 true)

| gate | accepted | true | precision | recall |
|---|---:|---:|---:|---:|
| cos>=0.9 | 7174 | 546 | 7.6% | 99.6% |
| cos>=0.9+patch>=0.1 | 2549 | 512 | 20.1% | 93.4% |
| cos>=0.9+patch>=0.15 | 1317 | 480 | 36.4% | 87.6% |
| cos>=0.9+patch>=0.2 | 553 | 419 | 75.8% | 76.5% |
| cos>=0.94 | 1856 | 529 | 28.5% | 96.5% |
| cos>=0.94+patch>=0.1 | 1047 | 510 | 48.7% | 93.1% |
| cos>=0.94+patch>=0.15 | 780 | 479 | 61.4% | 87.4% |
| cos>=0.94+patch>=0.2 | 501 | 419 | 83.6% | 76.5% |

### Town07 / cosplace (10000 pairs, 561 true)

| gate | accepted | true | precision | recall |
|---|---:|---:|---:|---:|
| cos>=0.9 | 272 | 272 | 100.0% | 48.5% |
| cos>=0.9+patch>=0.1 | 272 | 272 | 100.0% | 48.5% |
| cos>=0.9+patch>=0.15 | 272 | 272 | 100.0% | 48.5% |
| cos>=0.9+patch>=0.2 | 266 | 266 | 100.0% | 47.4% |
| cos>=0.94 | 18 | 18 | 100.0% | 3.2% |
| cos>=0.94+patch>=0.1 | 18 | 18 | 100.0% | 3.2% |
| cos>=0.94+patch>=0.15 | 18 | 18 | 100.0% | 3.2% |
| cos>=0.94+patch>=0.2 | 18 | 18 | 100.0% | 3.2% |

### Town07 / eigenplaces (10000 pairs, 780 true)

| gate | accepted | true | precision | recall |
|---|---:|---:|---:|---:|
| cos>=0.9 | 18 | 18 | 100.0% | 2.3% |
| cos>=0.9+patch>=0.1 | 18 | 18 | 100.0% | 2.3% |
| cos>=0.9+patch>=0.15 | 18 | 18 | 100.0% | 2.3% |
| cos>=0.9+patch>=0.2 | 18 | 18 | 100.0% | 2.3% |
| cos>=0.94 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.1 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.15 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.2 | 0 | 0 | 0.0% | 0.0% |

### KITTI07 / dinov2s (2210 pairs, 99 true)

| gate | accepted | true | precision | recall |
|---|---:|---:|---:|---:|
| cos>=0.9 | 668 | 77 | 11.5% | 77.8% |
| cos>=0.9+patch>=0.1 | 30 | 12 | 40.0% | 12.1% |
| cos>=0.9+patch>=0.15 | 10 | 8 | 80.0% | 8.1% |
| cos>=0.9+patch>=0.2 | 4 | 4 | 100.0% | 4.0% |
| cos>=0.94 | 100 | 34 | 34.0% | 34.3% |
| cos>=0.94+patch>=0.1 | 28 | 12 | 42.9% | 12.1% |
| cos>=0.94+patch>=0.15 | 10 | 8 | 80.0% | 8.1% |
| cos>=0.94+patch>=0.2 | 4 | 4 | 100.0% | 4.0% |

### KITTI07 / cosplace (2210 pairs, 132 true)

| gate | accepted | true | precision | recall |
|---|---:|---:|---:|---:|
| cos>=0.9 | 8 | 8 | 100.0% | 6.1% |
| cos>=0.9+patch>=0.1 | 8 | 8 | 100.0% | 6.1% |
| cos>=0.9+patch>=0.15 | 6 | 6 | 100.0% | 4.5% |
| cos>=0.9+patch>=0.2 | 4 | 4 | 100.0% | 3.0% |
| cos>=0.94 | 2 | 2 | 100.0% | 1.5% |
| cos>=0.94+patch>=0.1 | 2 | 2 | 100.0% | 1.5% |
| cos>=0.94+patch>=0.15 | 2 | 2 | 100.0% | 1.5% |
| cos>=0.94+patch>=0.2 | 2 | 2 | 100.0% | 1.5% |

### KITTI07 / eigenplaces (2210 pairs, 147 true)

| gate | accepted | true | precision | recall |
|---|---:|---:|---:|---:|
| cos>=0.9 | 4 | 4 | 100.0% | 2.7% |
| cos>=0.9+patch>=0.1 | 4 | 4 | 100.0% | 2.7% |
| cos>=0.9+patch>=0.15 | 4 | 4 | 100.0% | 2.7% |
| cos>=0.9+patch>=0.2 | 4 | 4 | 100.0% | 2.7% |
| cos>=0.94 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.1 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.15 | 0 | 0 | 0.0% | 0.0% |
| cos>=0.94+patch>=0.2 | 0 | 0 | 0.0% | 0.0% |

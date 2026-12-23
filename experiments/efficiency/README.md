# `experiments/efficiency` — what the verification path costs

`run_efficiency.py` measures the cost of one frame of the loop-verification
path on a single desktop CPU: the frozen DINOv2-S encoder, the pooled
retrieval step, the per-candidate patch agreement, the ORB match, and the
amortised per-frame cost when the verifier only runs on candidates that pass
the cosine gate.

## Run

```bash
python experiments/efficiency/run_efficiency.py \
    --model D:/NLM_2026/dinov2-small \
    --frames D:/NLM_2026/data_1128/NLM_Repro_Assets_20261128/datasets/Town07Data_IMU_Fusion
```

Outputs `results_efficiency.json` and `EFFICIENCY.md` next to the script.

## Method

- MACs are analytic, not profiled: a ViT block costs `N(12 d^2) + 2 N^2 d`
  multiply-accumulates, with `N = 1037` tokens, `d = 384`, 12 blocks.
- Latencies are medians of 7 runs after 2 warm-ups; `torch` runs with its
  default thread count (24 on the measurement host).
- The amortised rate (accepted candidates per frame) is taken from
  `experiments/patch_verify/results_patch_verify.json`: the accepted count at
  cosine ≥ 0.94 divided by all frames, with the population's stride of 5 taken
  into account.

## Result (2026-12-23, desktop CPU, no GPU)

| quantity | value |
|---|---|
| encoder parameters | 22.06 M (frozen) |
| encoder cost per frame | 31.93 GMAC / 63.86 GFLOP at 518×392 |
| encoder latency | 0.12–0.18 s/frame batch 1, 0.09–0.13 s/frame batch 8 |
| patch agreement per candidate | 0.40 MMAC, 2.8–4.2 ms |
| ORB match per candidate | 0.06 ms (136 / 226 keypoints on 160×120 frames) |
| accepted candidates per frame | 0.47 |
| verifier per frame, amortised | 1.4–2.0 ms (1–2% of the encoder) |
| memory | 88 MB fp32 encoder + 1.5 kB descriptor per frame |

The encoder dominates by three orders of magnitude and it is frozen, so the
only trainable part of the system is the 4.8 k-weight MLP. Latency varies by
run because the host is a shared desktop; the MAC counts are the
hardware-independent numbers and the manuscript quotes both.

## Caveats

- No GPU was available on the measurement host (`torch 2.9.1+cpu`), so no GPU
  latency is reported rather than estimated.
- The ORB numbers use the released 160×120 CARLA frames; a KITTI frame
  (1241×376) would cost more in feature extraction, which is not measured here.
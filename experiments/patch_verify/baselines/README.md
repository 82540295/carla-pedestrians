# Learned local-feature baseline on the same candidate pairs

The patch-agreement gate is a *verification* rule: given two frames that a
retrieval front end already proposed, decide whether they show the same place.
The obvious objection from a vision reviewer is "how does this compare with a
learned matcher on exactly that task?", so this directory runs SuperPoint +
SuperGlue over the candidate population the paper already uses and reports the
same statistics.

Nothing here re-mines candidates. `run_superglue_baseline.py` reads
`experiments/patch_verify/pairs/<seq>.csv` (written by
`run_patch_verify.py`) and looks up the frames by the same stride-5 indexing, so
both methods are scored on identical pairs and identical labels.

## Protocol

| item | setting |
| --- | --- |
| matcher | SuperPoint (max 1024 keypoints, threshold 0.005, NMS 4) + SuperGlue, `match_threshold` 0.2 |
| weights | `superglue_outdoor.pth` for every sequence (all of them are street scenes); `--weights indoor` exists only as a sensitivity check |
| input | grayscale, long side 640 px |
| geometric check | fundamental matrix, USAC_MAGSAC, 1.5 px |
| scores | `inliers` (count), `inlier_ratio` (inliers / matches), `matches` (raw SuperGlue matches) |
| metrics | AP and PR curve per score (`bilm.stats`), operating points, F1-calibrated threshold, threshold transfer across sequences, per-pair latency |

## Running it

```bash
# one-off: fetch the upstream code and weights (114 MB, includes the three .pth)
curl -L --ssl-no-revoke -o SuperGlueNet.zip \
  https://codeload.github.com/magicleap/SuperGluePretrainedNetwork/zip/refs/heads/master
python -c "import zipfile; zipfile.ZipFile('SuperGlueNet.zip').extractall(r'D:/bilm_tip/third_party')"

# the evaluation itself
python experiments/patch_verify/baselines/run_superglue_baseline.py \
    --superglue-root D:/bilm_tip/third_party/SuperGluePretrainedNetwork-master \
    --frames-root   D:/bilm_tip/data/frames/NLM_Repro_Assets_20261128/datasets \
    --seqs Town07Data_IMU_Fusion,KITTI07Data_IMU_Fusion,Town05Data_IMU_Fusion
```

`--limit N` caps the pairs per sequence for a smoke test. Per-pair scores are
checkpointed to `parts/<seq>.npz` every 200 pairs, so an interrupted run resumes
where it stopped instead of repeating an hour of GPU time; delete the file to
force a clean pass.

Town03 is not in the default sequence list because it contains no true revisit
pairs under the 10 m / 50 m-arc protocol, which leaves AP undefined there.

## Why this comparison is the honest one

The gate is scored on the *same* candidates as the matcher, so a higher AP means
the verification rule ranks the shortlist better, not that it saw easier pairs.
The trade-off that matters for the paper is cost: SuperGlue is ~0.25 s per pair
on this laptop GPU (single pair, 640 px), while patch agreement is a dot product
over 1036 DINOv2 tokens, ~0.4 MMAC per candidate and free once the frame is
encoded.
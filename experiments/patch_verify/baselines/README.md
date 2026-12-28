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

## Result (RTX 5070 Laptop, `results_superglue.json`)

AP over the identical candidate rows, three scores per method:

| sequence | pairs | pos | cos | patch | p90 | SuperGlue inliers | SuperGlue ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Town05 | 10000 | 155 | 0.0083 | 0.0082 | 0.0079 | **0.0974** | **0.1251** |
| Town07 | 10000 | 548 | 0.9087 | 0.8365 | 0.8286 | **0.9305** | 0.6494 |
| KITTI07 | 2210 | 103 | 0.2409 | 0.2172 | 0.2017 | **0.9208** | **0.8842** |
| macro | | | 0.3860 | 0.3540 | 0.3461 | **0.6496** | 0.5529 |

Cost: 67.7 ms per pair on Town07 (10 000 pairs / 677 s) and 70.6 ms on KITTI07
(2 210 pairs / 156 s), both figures including SuperPoint on both frames, the
matcher and MAGSAC.  Patch agreement is 0.40 MMAC per candidate, 1.4–2.0 ms per
frame amortised, i.e. roughly 40–50x cheaper per pair.

**Conclusion to write into the paper.** SuperGlue is a better *ranker* than
patch agreement once a pair has been proposed, decisively so on the two
sequences where the front end's ranking is weak (KITTI07 0.92 vs 0.24) and by a
small margin on Town07 (0.93 vs 0.91).  The gate's value is therefore not that
it verifies better, it is that it is cheap enough to run over the whole gallery
and accurate enough to keep every positive in a shortlist of ten
(`shortlist_recall.py`, recall@10 = 1.0 on all three sequences), which is what
makes learned verification affordable at all: brute-force SuperGlue over a
1000-frame gallery costs 70 s per query, over a 10-item shortlist 0.7 s.

**Two different recall numbers.** `SHORTLIST.md` uses recall@k = mean over
queries of the fraction of that query's positives kept (many queries have
several positives, so Town05 is 0.051 at k=1). The cascade figure in the paper
(`experiments/cascade/results_cascade.json`, Fig. 4) instead reports a
query-level top-1 hit rate on the same 143 positive-bearing queries: cosine
top-1 is a positive for 12/44, 68/76 and 14/23 queries, i.e. 94/143 = 65.7%
pooled. Do not quote the SHORTLIST.md R@1 values as top-1 accuracy.
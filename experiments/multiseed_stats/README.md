# Repeat-run statistics (`experiments/multiseed_stats`)

Small-sample statistics for the three repeat sets of the manuscript: every
parameter is frozen and only the CARLA traffic seed changes between runs.

| file | content |
|---|---|
| `data/town05_repeats.csv` | Town05 fixed-start route, 5 complete repeats (seeds 2003, 2005–2008): per-seed Sim(3) ATE RMSE (m) of VO, EKF core, EKF+scale and Full (scale + loop line), plus SE(3) values and fitted scales |
| `data/town05_repeats_run_log.csv` | run log: seeds 2001, 2002, 2004 aborted before 5 000 frames and are excluded; the five `ok=1` seeds are the scored repeats |
| `data/closed_loop_turnaround_n6.csv` | closed-loop Town01 turnaround, 6 repeats (`turn_s1`…`turn_s6`): anchored full-Sim(3) terminal drift (m), RMSE, median, p90, max, SE(3) terminal error and fitted scale, for EKF core, EKF+scale, loop line with the re-anchoring operator disabled (`NLM(S2off)`) and the deployed loop line (`NLM(S2on)`) |
| `data/p2_town03_town10_repeats.csv` | P2 repeat set (2026-12-07): Town03 and Town10HD fixed-start routes, 4 traffic seeds each (`t03_s1..s4`, `t10_s1..s4`, 5 000 frames, traffic 20 vehicles / 20 pedestrians): per-run Sim(3) ATE RMSE (m) of VO, EKF+scale and the full system (loop line, S2off, PR head on) |
| `compute_multiseed.py` | reads the CSVs, calls `bilm.stats` (mean ± sample std, one-sided paired Wilcoxon signed-rank with exact null distribution, seeded percentile bootstrap of the paired median) and writes `results_multiseed.json` + `MULTISEED.md` |

## Run

```bash
python experiments/multiseed_stats/compute_multiseed.py
```

Outputs are written next to the script (`results_multiseed.json`,
`MULTISEED.md`). The script needs only `numpy` and `scipy`.

## Provenance of the CSVs

Both CSVs were exported on 2026-12-04/05 from the archived repeat trajectories
of the KBS run tree (`repeat_exp/`: `nlm_data/fixed_s*`, `reps_fixed/fixed_s*`,
`turn_runs/turn_s*`, `nlm_data/turn_s*`), and are the per-run numbers behind
KBS Supplementary Section S.5. They were re-checked for this workspace by
recomputing every cell from those raw trajectories with `bilm.metrics`
(`sim3_metrics` for the Town05 table, `anchored_metrics(..., anchor=500)` on
frames `>= 400` for the turnaround): all 20 Town05 cells and all 24 turnaround
cells agree with the CSVs to at most 5e-4 m (the CSVs store three decimals).

`data/p2_town03_town10_repeats.csv` was exported on 2026-12-23 from the P2
repeat batch (`D:\NLM_2026\repeat_exp\`: `nlm_data\t03_s1..s4`,
`nlm_data\t10_s1..s4`, `p2_logs\<run>.eval.json`, `turn_runs\<run>\repeat_control.txt`,
drivers `P2_REPEAT_CORE.m` / `P2_REPEAT_FULL.m`). Every cell was recomputed
from the raw trajectories with `bilm.metrics.sim3_metrics`: VO from
`visual_odometry.txt` (`vo_x/vo_y/vo_z`), EKF+scale from `fusion_pose.txt`
(all eight runs were replayed with the depth-scale head active, so
`fusion_pose_scaled.txt == fusion_pose.txt`), full system from
`slam_results_scale_nlm/trajectories.mat`; all 24 cells agree with the
`p2_logs` eval JSON to ≤ 0.005 m. The unscaled EKF core was not replayed in
this batch and is not a column here. The loop line runs with
`NLM_SIM3_REANCHOR=false` (S2off, PR head `pr_embeddings_ft.mat`, τ = 0.94).

## Reading the numbers

* Town05 repeats: the loop line is **not** an established gain on this route —
  `Full − EKF+scale = +0.92 ± 2.31` m (2/5 repeats better; one-sided Wilcoxon
  p = 0.78). The scale branch is (`EKF+scale − EKF = −17.02 ± 4.93` m, 5/5,
  p = 0.031, the smallest attainable for n = 5).
* Closed-loop turnaround: the deployed loop line ends at 15.23 ± 23.11 m
  (median 6.69 m) against 765.84 ± 24.57 m for the EKF core; lower in all 6
  repeats (one-sided Wilcoxon p = 0.0156, the smallest attainable for n = 6);
  disabling the re-anchoring operator leaves 371.40 ± 303.60 m, so the
  operator, not the drift field, carries the recovery.
* P2 repeat set (Town03 / Town10HD, n = 4): all eight runs were replayed with
  the depth-scale head active, so the EKF row is EKF+scale and the loop line
  (S2off) is the full-system row for the fixed-start town configuration; the
  unscaled core was not replayed. On Town10HD
  the full system is below EKF+scale in all 4 repeats, `−0.80 ± 0.52` m
  (p = 0.0625, the smallest attainable for n = 4); on Town03 it is not,
  `+0.38 ± 1.65` m, better in 3/4 (p = 0.44). EKF+scale beats VO in all 4
  repeats on both towns (−23.03 ± 7.22 m and −28.41 ± 9.01 m, p = 0.0625).
  Reported as spread and direction only; the full system's margin over
  EKF+scale on fixed-start routes is small and town-dependent.
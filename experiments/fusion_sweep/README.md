# The crossover in Section III-C: what it is, and what it is not

The manuscript describes the visual--vestibular fusion as a complementary pair
with a crossover at `omega_c = 10 rad/s`. Two things are worth separating.

**What the code does.** The deployed filter is `EKF_VIO`: an inertial
prediction followed by a visual measurement update whose gain follows from the
process and measurement covariances (`legacy/neuro/00_collect_data/IMU_Vision_Fusion_EKF.py`,
`imu_prediction` and `visual_update`). There is no hand-set low-pass/high-pass
pair anywhere in that path. The only occurrence of `omega_c = 10` in the
repository is in `legacy/neuro/generate_imu_visual_fusion_python.py`, which
draws `fig/imu_visual_complementary_fusion.pdf`. In other words Section III-C
currently describes the figure, not the filter.

**What the data says.** `measure_crossover.py` treats the recorded streams as a
black box: with `r = v_fused - v_imu` and `d = v_vis - v_imu` it estimates
`H(w) = S_rd / S_dd` by Welch spectra and fits `1/sqrt(1+(w/wc)^2)` over the
band where the coherence is above 0.3.

| sequence | fitted wc (rad/s) | coherence | band bins |
| --- | --- | --- | --- |
| Town07 | 200 (grid ceiling) | 0.51 | 35 |
| Town05 | 200 (grid ceiling) | 0.53 | 25 |
| Town03 | 62.7 | 0.48 | 29 |
| Town10HD | 62.7 | 0.48 | 38 |

Two of the four run into the ceiling of the search grid, and the coherence is
around 0.5, so the honest reading is not "the crossover is 63--200 rad/s" but
"the deployed filter is not a single LTI filter, and its effective response
sits well above the design value and outside the band where the fit is
trustworthy". That is what the paper now says in Section V.

**Why there is no ATE sweep.** An earlier version of this directory replayed a
literal complementary filter at a grid of crossovers and scored Sim(3) ATE.
It was dropped: the replay correlates with the logged fused velocity at
`r = -0.12`, which means it is modelling a different filter, and reporting its
ATE would have been a number about a system nobody runs. Making the literal
pair real means moving it into `EKF_VIO` and re-running the trajectories; that
is a code change to the filter, not an experiment about it.

Files: `measure_crossover.py` (the measurement), `results_crossover.json` (its
output). Both run in seconds on a CPU.
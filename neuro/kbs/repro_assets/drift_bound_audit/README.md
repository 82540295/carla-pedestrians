# drift_bound_audit

Coverage audit behind Supplementary Section S.8, "What the Drift Interface Can Bound".

The `DriftBound` query returns an interval over a route segment. The paper reports no run that
exercises it, and the corrected map stores no covariance, so the audit is made on the
uncorrected EKF core, which is the demanding case. Three candidate intervals are scored against
the realised drift of 25 s (500 frame) segments:

| interval | definition | fitting |
|---|---|---|
| covariance | `3*sqrt(2) * (sigma_i + sigma_j)` | none, uses the logged `uncert_*` field |
| calibrated | `rho * L` | `rho` = 95th percentile of drift per metre on the six closed-loop repeats |
| assumption-free (widest tested) | `2 * L` | none |

`L` is the ground-truth arc length of the segment. A trajectory is aligned to ground truth once
by SE(3) Umeyama over its full length, so the segment error is the residual drift after global
alignment; it is not comparable to the terminal drift of Table 16, which uses the anchored
Sim(3) caliber.

## Reproduce

```
python3 driftbound_eval.py --data-root <path to datasets/>
```

Expected output (`driftbound_eval.json`):

```
rho (p95 on the six closed-loop repeats) = 1.7138
closed    n=120  covariance 4%   rho*L 95%   2L 98%
controls  n= 12  covariance 0%   rho*L 100%  2L 100%
town05    n= 50  covariance 8%   rho*L 98%   2L 98%
kitti     n=  2  covariance 0%   rho*L 100%  2L 100%
median sigma = 0.84 m, median segment error = 31.3 m, ratio = 9.0
```

The two figures quoted in the text and in Table S.x, 4 per cent coverage and a ninefold gap at
the median, are the first and the last of these numbers.

## The alarm sweep (Section 4.5)

Section 4.5 prices one decision on the same windows: alarm iff `rho * L > tau`, meaning
relocalise rather than keep dead reckoning.

```
python3 driftbound_windows.py --data-root <path to datasets/>
```

Writes `driftbound_windows.json` (184 rows, one per 25 s window, with `e`, `L`, `sigma`) and
`alarm_eval.json` (the sweep). Expected:

```
tau  40 m  alarm 97.3%  misses 0  max quiet 14.5 m
tau  50 m  alarm 96.7%  misses 0  max quiet 14.5 m
tau  60 m  alarm 95.1%  misses 0  max quiet 21.2 m
tau  75 m  alarm 54.3%  misses 2  max quiet 86.7 m
tau 100 m  alarm 11.4%  misses 0  max quiet 96.3 m
tau 150 m  alarm  9.2%  misses 0  max quiet 99.3 m
```

At 100 m the alarm fires on 21 of 184 windows and no window that ends beyond the tolerance stays
quiet. The two misses at 75 m both come from `turn_s1`, so the boundary between sound and unsound
is set by one run. The tolerance was read off the same windows, and the run, not the window, is
the resampling unit, since windows inside a run are correlated. Resampling the 13 runs puts the
alarm rate at 100 m between 4.9% and 21.4%, with no run contributing a miss; thirteen runs bound
that absence only at 3/13 = 23% by the rule of three. The paper therefore calls this a descriptive
operating point.

`alarm_eval.json` carries `per_run` counts for every tolerance and a `cluster_bootstrap` block
(5000 resamples of the run labels, seed 0) with the interval above and the probability that a
resampled set contains a missing run.

## Reading

The covariance field shrinks to sub-metre values while the displacement over 25 s is wrong by
tens of metres, so it cannot bound drift and the paper does not return it. What the query returns
instead is the calibrated envelope with the coverage measured for its rate, together with the rule
it serves: re-anchor when the envelope exceeds the tolerance. That envelope is wider than the
distance travelled, which is the honest price of a bound that does not under-report. The per-metre
rate is 1.71 on CARLA and 0.26 on KITTI 07, the same sim-to-real gap the scale head shows in
Section S.1, so the rate is carried as a per-domain field rather than as a constant.

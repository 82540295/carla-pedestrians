# Stereo dorsal path: first measurement

Goal (adviser): the input should be a pair of eyes, as a person has. The mono core
cannot observe the scale of a translation, which is why it carries a `log metric
scale` state fed by depth statistics or turn kinematics. A rectified pair removes
that: disparity is depth in metres.

## What was measured

`experiments/vo/stereo_metric.py`, KITTI 00, every 5th frame, 194 usable pairs.
SGBM disparity on the pair at frame t, ORB matches into frame t+1, 3D points from
disparity, PnP with RANSAC.

| quantity | value |
|---|---|
| scale ratio, median | 0.9994 |
| scale error, median | **1.76 %** |
| per-pair translation error, median | 0.060 m |
| PnP inliers, median | 214 |

So the scale of a step is measured to under two percent instead of estimated. That
is the number the `log metric scale` state has to be compared against, and it is the
argument for deleting the state rather than tuning it.

## Consequences for the method

1. EKF: ten states become nine; the scale state goes, scale enters as a measurement.
2. Node insertion: the 0.5 m threshold is applied to measured metres, not estimated
   ones.
3. Ventral stream: unchanged for now, deliberately. Whether both eyes feed the place
   descriptor is an ablation, not an assumption; if the left image alone recognises
   as well, adding the second costs compute for nothing.

## Binding constraints from here on

1. **The input is a stereo pair.** Not an evaluation scaffold any more. The dorsal
   stream consumes disparity and reports metric motion; the `log metric scale` state
   is to be deleted rather than tuned.
2. **The processing must follow what a person does.** Every module has to name the
   step it stands for and, when cut, the failure it produces. A module that cannot be
   given that sentence does not belong in the method section, however well it scores.
3. Performance is a same-order constraint, not the claim. No chasing ORB-SLAM3 or
   VINS-Fusion on trajectory error; if a comparison is needed, it is made at the
   decision level, on the same candidate pairs.

## Order of work, and why this order

Take the disparity baseline first (done), then the dorsal integration, then the
ablation on the ventral side. If stereo turns out not to help the trajectory, the
loss is one re-run rather than a rewrite. The loop-closure tables are re-derived
last, because a better front end shrinks the error that loops were recovering and
changes what those tables are evidence for.
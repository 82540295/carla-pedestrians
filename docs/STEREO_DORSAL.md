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

## What blocks step 1 (found on inspection)

The ten-state filter is not in this repository. `bilm/` holds geometry, metrics,
gates and sequence IO — the verifier side — and the EKF that carries the `log metric
scale` state lives in the MATLAB core that the KBS manuscript describes. So "delete
the state and feed metric motion" cannot be done by editing Python here; it is either
MATLAB work or a change of what the paper claims the filter does.

Two ways out, and the choice matters:

1. **MATLAB route.** Port the stereo disparity motion into the core, drop the scale
   state, re-run the CARLA/KITTI trajectories. Honest, and matches the method section
   as written, but it is days of work in a language the rest of this repository does
   not use, and every trajectory number in the paper moves.
2. **Claim route.** Leave the filter as published and stop claiming it is the novelty.
   The paper's object is the judge; the stereo pair is what makes the judge's second
   stage metric. Under this route the ten-state description stays as background, and
   the contribution is stated as the two-stage decision plus its audit.

Recommendation: 2 now, 1 only if a reviewer or the adviser insists that the filter
itself must be stereo-native. Route 2 costs no re-runs and does not weaken any claim
the paper currently makes; route 1 risks the whole result set for a gain that the
adviser has already said is not the point.

## Where the filter actually lives

`https://github.com/OpenHUTB/carla-pedestrians`, branch `hutb` (read-only for this
work), 380 MATLAB sources. The relevant trees:

- `neuro/01_conjunctive_pose_cells_network/` --- grid cells and head-direction
  network, the pose substrate;
- `neuro/02_multilayered_experience_map/` --- node creation and map growth;
- the EKF and loop modules sit alongside these and carry the scale state.

Route 1 therefore means **copying** (never editing) the needed `.m` files into the tip
branch and adding a stereo input adapter that replaces the depth-statistics and turn-
kinematics scale source with disparity. The filter equations stay as published; only
its measurement of translation changes.

## Running MATLAB here (it cannot quit)

`D:\matlab\matlab_2021b\bin\matlab.exe` is R2021b and works, but `exit`, `quit` and
therefore `-batch` all fail with *function or variable 'Settings' not recognised* ---
the shutdown path of this repacked install is broken. Project code is unaffected.

`tools/run_matlab.ps1` works around it: the `.m` script writes its results to a file,
the wrapper waits for that file and then kills the process. Verified: version
9.11.0.1769968, `gc_iteration` and `exp_map_iteration` both found (exist = 2).

## Order of work, and why this order

Take the disparity baseline first (done), then the dorsal integration, then the
ablation on the ventral side. If stereo turns out not to help the trajectory, the
loss is one re-run rather than a rewrite. The loop-closure tables are re-derived
last, because a better front end shrinks the error that loops were recovering and
changes what those tables are evidence for.
## The dorsal path now reads metres, not a gain

`stereo_trans.m` returns the translation between two frames measured from a rectified
pair: disparity gives depth at the left frame, PnP against the next left frame gives the
motion. Over 239 consecutive pairs of KITTI 00 the per-frame relative error is 2.3%
(median), against 77% for the best single constant in the monocular proxy.

The constant `ODO_TRANS_V_SCALE` exists because one camera leaves the scale of a
translation unobservable. Switching the input to a pair removes the reason for the
constant, not merely its value; `MAX_TRANS_V_THRESHOLD` goes with it, since it was there
to catch the proxy's mis-matches and a solved pair reports its own inlier count instead.

## Simulator: OpenHUTB, and its own client

All CARLA frames for this branch come from the OpenHUTB simulator
(`D:\openhutb\hutb_simulator\hutb\CarlaUE4.exe`), which carries Town01-Town15 plus the
project's own `HutbCarlaCity`. It must be driven by the client shipped with it:
`PythonAPI/carla/dist/hutb-2.10.1-*.whl`. The wheel is named `hutb` but installs the
module as `carla`, so existing `import carla` scripts need no change.

The official client does not work against it. carla 0.9.16 against this server dies on
the first image with `Assertion failed ... carla/sensor/data/Array.h:132`, on Town03 and
Town05 alike, with no frames written; the server reports its own build `3ea2130ed`, so
this is a serialisation mismatch, not a map or a parameter. After such a crash the
simulator keeps a bad state and simply restarting it yields get_world/load_world
timeouts on port 2000 - kill the process, clear `Saved/`, then start again.

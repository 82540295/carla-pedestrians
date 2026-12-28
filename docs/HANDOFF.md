# Handoff

Where the branch stands, what is settled, and what is still open. Written to be read
cold, without the conversation that produced it.

## The claim the paper now makes

The contribution is not accuracy. It is that the judgement which decides whether two
frames are the same place is split into two stages that correspond to two things a person
does, and that each stage can be removed and shown to break something specific:

1. **Recognition** - a cosine gate on a 192-d descriptor. Fast, cheap, and it cannot
   reject look-alikes: at the 0.90 floor that keeps true revisits, 9 211 pairs on KITTI 00
   sit above the gate while being more than twenty metres apart.
2. **Verification** - patch agreement between the two frames. The second stage is what
   decides whether a loop closure is worth anything: at the 0.30 agreement threshold it
   rejects every one of those far look-alikes (9 211 / 5 828 / 2 752 on 00/05/06, the
   largest agreement 0.274) and keeps 162 / 66 / 72 of the 871 / 375 / 204 true revisits
   that pass the descriptor gate (the 300 constraints of Table tab:constraint_prec).

Performance is treated as a constraint of the same order, not as the selling point, per
the supervisor's direction: the method should resemble what a person does, and the
evidence should be an ablation ladder rather than a leaderboard.

## Numbers that the manuscript depends on

| Quantity | Value | Where it comes from |
| --- | --- | --- |
| ATE, no loops / verified | 24.865 / 10.101 m (00), 10.394 / 7.249 (05), 4.931 / 2.236 (06) | `experiments/loop_closure/results_thr030_*.json` |
| Reduction, 95% interval | 59.38% [55.5, 60.4]; 30.26% [26.8, 30.3]; 54.65% [50.4, 54.7] | `results_bootstrap_*.json`, sixty draws each |
| Cosine only | 166.7 / 147.9 / 132.2 m (6.7x / 14x / 27x) | same |
| Candidates, gate that stopped them | 18 180 / 11 060 / 4 420 | `results_gate_audit.json` |
| Look-alikes above 0.90 | 9 211 / 5 828 / 2 752, all refused | `experiments/vpr_external/results_hard_negatives.json` |
| Constraint precision at 0.30 | 300 / 300 | `paper/tables/loop_closure.tex` |
| Mono displacement proxy | r = 0.225, 77% median error | `experiments/vo/results/proxy_*` |
| Stereo displacement, KITTI | 2.30 / 2.15 / 1.76% | `stereo_disp_*.csv` |
| Stereo displacement, OpenHUTB | 5.88% at 640x480, 3.24% at 1280x720 | `stereo_displacement.csv` in each run |

`tools/paper/check_numbers.py` re-derives the last column from the results tree and
reports any decimal in the .tex that does not appear there. It currently reports zero
untraceable decimals out of 682.

## Input: the pair, not one camera

`neuro/03_visual_odometry/stereo_trans.m` replaces
`transV = minDiffIntensityRot * ODO_TRANS_V_SCALE` with a measured translation in metres:
disparity gives depth at the left frame, PnP against the next left frame gives the motion.
The constant existed because one camera leaves the scale of a translation unobservable; a
rectified pair removes the reason for the constant, not merely its value, which is why the
manuscript does not describe this as a recalibration.

The table is per sequence and the function refuses to borrow another sequence's. The
monocular path carried four constants across datasets; a silent fallback would reintroduce
exactly that, in metres and without a warning.

## Data

Both stereo runs are archived at `https://git.code.tencent.com/82540295/stereo` (private,
ID 416424), raw layout, PNG through Git LFS:

- `stereo_Town03_hutb` - 640x480, 2 400 pairs, 1.93 GB
- `stereo_Town03_720p` - 1280x720, 2 400 pairs, 7.7 GB

Nine thousand six hundred LFS objects are tracked; two frames were re-fetched from a fresh
clone and their oids matched the local sha256 byte for byte. The local copies are kept:
they are the working set, and they are the only copy that has been used in a run.

Tencent Git over HTTPS needs the password's `@` escaped as `%40`. Without that the URL is
parsed with the wrong host and every symptom looks like a token or SSH problem.

## Simulator

Everything comes from the OpenHUTB simulator at
`D:\openhutb\hutb_simulator\hutb\CarlaUE4.exe`, driven by its own client
`PythonAPI/carla/dist/hutb-2.10.1-*.whl` - the wheel is named `hutb` but installs the
module as `carla`. The official client dies on the first image with an `Array.h:132`
assertion, on any map, with no frames written. After such a crash the simulator keeps a bad
state; kill it, clear `Saved/`, restart.

`tools/collect_stereo.py` takes `--width/--height`, and the disparity search range in
`experiments/vo/stereo_displacement_carla.py` scales with the width, because doubling the
resolution doubles every object's disparity and a fixed 64 would quietly move the nearest
measurable depth from 2.7 m to 5.4 m.

## Open

- **KBS decision.** Same work cannot be submitted twice. If it comes back major revision,
  revise and stay; if rejected, the TIP submission follows. The cover letter has three
  mutually exclusive paragraphs on the relationship to KBS and an unfilled `<date>`.
- **Anonymity before visibility.** The Tencent tenant forbids public projects outright
  (only "private" exists, verified on the creation form), so sharing data with reviewers
  means adding an account as Reporter or issuing a read-only deploy token, not publishing.
- **Not attempted, deliberately.** A monocular-to-stereo comparison against ORB-SLAM3 or
  VINS-Fusion. The manuscript bounds the claim instead of chasing the comparison, and the
  limitations section says so.
- **Kept in reserve.** A 2560x1440 run would buy roughly another point of accuracy. It
  changes nothing about the constant the chain has or does not have, so it waits for a
  reviewer to ask.
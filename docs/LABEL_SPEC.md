# Label specification

One page, so that "true revisit" means the same thing in every table. Written after a
round in which three different geometric gates and one inherited label set disagreed with
each other and with ground truth, and nobody could say which number was wrong because the
definition was never written down.

## The definition

A candidate pair (`qi`, `cj`) is a **true revisit** when both hold on ground truth:

- **distance** `||p(qi) - p(cj)|| < 5.0 m`
- **heading** `|wrap(psi(cj) - psi(qi))| < 60 deg`

A pair is a **false** candidate when `> 20.0 m` apart. Pairs between 5 and 20 m are
**excluded**: close enough that the answer is arguable, far enough that calling them false
would be dishonest. They are neither positive nor negative and must not enter precision or
recall.

This is the same rule used to relabel the KITTI candidate sets, so the numbers are
comparable across sequences by construction.

## Frame indexing

- **Frames on disk** are zero-padded and start at `000000.png` for KITTI and `0001.png`
  for the CARLA towns. The two conventions differ; check before indexing.
- **Candidate rows** carry `qi`, `cj` in the index space of the sequence's own frames.
  For the KITTI candidate files the values are already multiplied by the sampling stride,
  so they index frames directly; this was verified by relabelling and must be re-verified
  if those files are regenerated.
- **Ground truth** rows correspond one-to-one with frames, in order, with no stride.

Any new sequence must be checked the same way before its labels are trusted: take ten
positive pairs, look up both frames, and confirm the ground-truth positions are metres
apart, not tens of metres.

## Ground-truth columns

- KITTI: `poses/<seq>.txt`, 3x4 matrices, row-major, 12 numbers per line.
- CARLA towns: `ground_truth.txt` with a header
  `timestamp,pos_x,pos_y,pos_z,roll,pitch,yaw`. Position in metres, yaw in radians.
  Note the header: `np.loadtxt` fails on it, and a silent column shift would mislabel
  every pair.

## Verification that the spec is implemented

Run the relabelling on KITTI 00 and compare against the published positive count:

    python experiments/vpr_external/relabel_pairs.py --seq 00

Expected: **906 positives** out of the candidate set. If the count differs, the spec and
the implementation have drifted apart, and no downstream number is trustworthy until they
agree.

## Why this page exists

A label set inherited from an earlier pipeline marked 548 pairs of Town07 as revisits while
the ground truth puts every one of them at least 78 m apart, with a median heading
difference of 84 degrees. Every table computed against that label measured something other
than revisiting, and nothing in the repository said what. A one-page definition would have
caught it in the first ten minutes.
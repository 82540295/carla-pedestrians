# The scale is a tuned constant, not a state

Reading the copied core changes what step 1 of the stereo plan has to do.

`neuro/09_vestibular/config_imu_visual_fusion.yaml` carries
`visual_odometry.velocity_scales.translation: 40`, and
`neuro/03_visual_odometry/visual_odometry_up.m` (line 60) "defines the scale of
translational velocity, rotational velocity, and pitch velocity" as constants. There is
no log-scale state in the code. The ten-state description in the paper corresponds to
the KBS text; in the implementation the metric meaning of a translation is carried by a
hand-tuned multiplier, per dataset.

That is a stronger argument than the one we were going to make. A state that is
estimated can at least be defended as estimation; a constant tuned per dataset is
exactly the thing a stereo pair deletes. The adapter therefore does not replace a
state, it replaces a constant:

1. from the rectified pair, measure the metric translation per frame interval
   (`experiments/vo/stereo_metric.py` already does this, 1.76 % median scale error on
   KITTI 00);
2. fit the multiplier that maps the core's visual velocity onto those metres for one
   sequence, and check that the same multiplier holds on a second sequence. If one
   constant serves both, the tuning was carrying no dataset-specific information and
   can be replaced by the measurement;
3. if the constants differ across sequences by more than the measurement error, that
   difference is the paper's evidence: the mono pipeline was calibrated, the stereo one
   is measured.

Open question that must be answered before writing any .m: what the constant multiplies.
`velocity_scales.translation` is not documented in the copied tree, and guessing its
units is how silent errors get in. Read `visual_odometry_up.m` around line 60 first.
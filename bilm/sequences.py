"""Canonical sequence and configuration registry used across the workspace."""

#: Dataset directory names as released in the frames-free reproduction bundle.
SEQUENCES = (
    "Town05Data_IMU_Fusion",
    "Town03Data_IMU_Fusion",
    "Town07Data_IMU_Fusion",
    "Town10HDData_IMU_Fusion",
    "KITTI07Data_IMU_Fusion",
    "KITTI09Data_IMU_Fusion",
)

#: Short names used for the EKF+scale backup directory (fp_head030.txt).
SHORT_NAMES = {
    "Town05Data_IMU_Fusion": "Town05",
    "Town03Data_IMU_Fusion": "Town03",
    "Town07Data_IMU_Fusion": "Town07",
    "Town10HDData_IMU_Fusion": "Town10HD",
}

#: The five tuned sequences (constants were fixed on these; KITTI09 is held out).
TUNED_SEQUENCES = SEQUENCES[:5]

#: Sequence used by the closed-loop re-anchoring benchmark.
CLOSED_LOOP_SEQUENCE = "Town01Turnaround_IMU_Fusion"

#: Configuration names, matching the keys of the reference ``se3_metrics.json``.
CONFIGS = ("VO", "EKF", "EKF+scale", "NLM-loopline", "NLM-fullsystem", "ORB-only")

#: Trajectory artifact location of each configuration, relative to a sequence directory.
#: ``EKF+scale`` lives in the backup root instead (see :func:`bilm.seqio.load_ekf_scale`).
TRAJECTORY_SUBDIRS = {
    "NLM-loopline": ("slam_results", "trajectories.mat"),
    "NLM-fullsystem": ("slam_results_scale_nlm", "trajectories.mat"),
    "ORB-only": ("slam_results_orbonly", "trajectories.mat"),
}


def short_name(sequence: str) -> str:
    """Return the short label of a sequence directory name (or the name itself)."""
    return SHORT_NAMES.get(sequence, sequence.replace("Data_IMU_Fusion", ""))
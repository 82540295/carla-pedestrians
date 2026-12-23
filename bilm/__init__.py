"""BILM research toolkit (TIP submission workspace).

Pure-Python utilities for the evaluation and reproduction pipeline:

- :mod:`bilm.sequences` -- canonical sequence/configuration registry
- :mod:`bilm.seqio`     -- loaders for ground truth, EKF/VO trajectories, IMU and MAT records
- :mod:`bilm.geometry`  -- Sim(3)/SE(3) trajectory alignment (Umeyama)
- :mod:`bilm.metrics`   -- ATE, terminal drift and anchored-caliber metrics
- :mod:`bilm.gates`     -- loop-candidate verification rule and patch-agreement statistics
- :mod:`bilm.manifest`  -- SHA-256 manifest verification for released bundles
- :mod:`bilm.cli`       -- command-line entry point (``python -m bilm``)
"""

from . import gates, geometry, manifest, metrics, seqio, sequences

__version__ = "0.2.0"

__all__ = ["gates", "geometry", "manifest", "metrics", "seqio", "sequences", "__version__"]
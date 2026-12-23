"""Small-sample statistics for repeat-run experiments.

The repeat sets in this manuscript are tiny (``n = 5`` or ``n = 6`` paired runs),
so the package reports distribution-free paired tests with exact null
distributions and avoids normal-theory approximations:

- :func:`summarize` -- ``n``, mean, sample standard deviation (``ddof = 1``),
  median, min and max of one sample (NaN-safe);
- :func:`paired_wilcoxon` -- Wilcoxon signed-rank test on the paired
  differences ``a - b`` (one-sided ``alternative="less"`` tests "``a`` smaller
  than ``b``");
- :func:`bootstrap_median_ci` -- percentile bootstrap confidence interval for
  the median of paired differences (seeded, deterministic).
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy.stats import wilcoxon

__all__ = ["summarize", "paired_wilcoxon", "bootstrap_median_ci"]

_NAN = float("nan")


def summarize(values: Sequence[float] | np.ndarray) -> Dict[str, float]:
    """Descriptive statistics of one sample; non-finite entries are dropped."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n = int(v.size)
    if n == 0:
        return {"n": 0, "mean": _NAN, "std": _NAN, "median": _NAN, "min": _NAN, "max": _NAN}
    return {
        "n": n,
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if n > 1 else _NAN,
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def paired_wilcoxon(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    alternative: str = "less",
    zero_method: str = "wilcox",
) -> Dict[str, float]:
    """Wilcoxon signed-rank test on ``d = a - b``.

    ``alternative="less"`` is the one-sided hypothesis that ``a`` is smaller
    than ``b``.  With ``n <= 25`` and no ties SciPy evaluates the exact null
    distribution, which is the appropriate choice for the repeat sets here
    (``n = 5`` gives a smallest attainable one-sided p of 0.03125, ``n = 6``
    of 0.015625).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired samples must have the same shape")
    d = a - b
    d = d[np.isfinite(d)]
    n = int(d.size)
    out: Dict[str, float] = {
        "n": n,
        "n_a_lt_b": int((d < 0).sum()),
        "mean_diff": float(d.mean()) if n else _NAN,
        "std_diff": float(d.std(ddof=1)) if n > 1 else _NAN,
        "median_diff": float(np.median(d)) if n else _NAN,
        "stat": _NAN,
        "p": _NAN,
    }
    if n == 0 or bool(np.all(d == 0)):
        return out
    res = wilcoxon(d, alternative=alternative, zero_method=zero_method)
    out["stat"] = float(res.statistic)
    out["p"] = float(res.pvalue)
    return out


def bootstrap_median_ci(
    diff: Sequence[float] | np.ndarray,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, float]:
    """Percentile bootstrap CI of the median of paired differences."""
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"lo": _NAN, "hi": _NAN, "n_boot": int(n_boot), "alpha": float(alpha), "seed": int(seed)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(int(n_boot), d.size))
    med = np.median(d[idx], axis=1)
    lo, hi = np.percentile(med, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {"lo": float(lo), "hi": float(hi), "n_boot": int(n_boot), "alpha": float(alpha), "seed": int(seed)}
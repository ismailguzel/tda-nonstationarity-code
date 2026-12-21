"""Shared definitions for paired fold inference and reporting strata."""
import numpy as np
from scipy.stats import t


def level_mask(levels, key):
    """L5 belongs in all, but not in the pooled L1–L4 comparison."""
    if key == "all":
        return np.ones(len(levels), dtype=bool)
    if key == "1-4":
        return (levels >= 1) & (levels <= 4)
    return levels == key


def corrected_test(differences, folds):
    """Two-sided Nadeau–Bengio test for equally sized test folds.

    If all paired scores tie, assign p=1 conservatively. Otherwise a
    constant difference has no estimable t statistic. Return NaN for it.
    """
    d = np.asarray(differences, dtype=float)
    if folds < 2 or d.shape != (folds,) or not np.isfinite(d).all():
        raise ValueError("Expected one finite difference per paired fold")
    if np.all(d == d[0]):
        return d[0], 0.0, 1.0 if d[0] == 0 else np.nan
    se = np.sqrt(d.var(ddof=1) * (1 / folds + 1 / (folds - 1)))
    return d.mean(), se, 2 * t.sf(abs(d.mean() / se), folds - 1)

"""Convergence-order estimation. The 'reference' used by callers is itself a numerical solution."""
from __future__ import annotations
import numpy as np


def observed_order(h, err):
    """Least-squares slope of log(err) vs log(h) (ignores non-positive errors)."""
    h, err = np.asarray(h, float), np.asarray(err, float)
    m = (err > 0) & np.isfinite(err)
    if m.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(h[m]), np.log(err[m]), 1)[0])

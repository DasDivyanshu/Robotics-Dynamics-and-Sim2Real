"""Sensitivity analysis.

local_sensitivity: one-at-a-time finite differences about the nominal point. Because tracking-error
metrics are V-shaped (minimum near zero mismatch), we report the one-sided changes and their mean
absolute slope instead of a central derivative.
rank_sensitivity: global, sample-based Spearman rank correlation between sampled relative deviations
(signed and absolute) and a metric. This is a screening measure of monotone association, not a variance
decomposition (no Sobol indices are computed).
"""
from __future__ import annotations
from typing import Callable, Dict, Sequence
import numpy as np
from scipy.stats import spearmanr
from ..parameters import ManipulatorParameters, ParameterError
from .models import apply_relative


def local_sensitivity(metric_fn: Callable[[ManipulatorParameters], float], nominal: ManipulatorParameters,
                      names: Sequence[str], rel_step: float = 0.1) -> Dict[str, Dict[str, float]]:
    base = metric_fn(nominal)
    out: Dict[str, Dict[str, float]] = {}
    for n in names:
        entry = {"baseline": base}
        for tag, s in (("plus", rel_step), ("minus", -rel_step)):
            try:
                entry[tag] = metric_fn(apply_relative(nominal, {n: s})) - base
            except ParameterError:
                entry[tag] = float("nan")
        vals = [abs(entry[t]) for t in ("plus", "minus") if np.isfinite(entry[t])]
        entry["mean_abs_slope"] = float(np.mean(vals) / rel_step) if vals else float("nan")
        out[n] = entry
    return out


def rank_sensitivity(names: Sequence[str], deltas: np.ndarray, y: np.ndarray) -> Dict[str, Dict[str, float]]:
    deltas, y = np.asarray(deltas, float), np.asarray(y, float)
    ok = np.isfinite(y)
    out = {}
    for j, n in enumerate(names):
        r_s = spearmanr(deltas[ok, j], y[ok]).statistic
        r_a = spearmanr(np.abs(deltas[ok, j]), y[ok]).statistic
        out[n] = {"spearman_signed": float(r_s), "spearman_abs": float(r_a)}
    return out

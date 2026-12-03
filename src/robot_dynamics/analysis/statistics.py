"""Summary statistics for Monte Carlo output. Extremes are OBSERVED extremes, not guaranteed bounds."""
from __future__ import annotations
from typing import Dict
import numpy as np
from scipy import stats


def summarize(x, confidence: float = 0.95) -> Dict[str, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return {"n": 0}
    out = {"n": n, "mean": float(x.mean()), "median": float(np.median(x)), "min_observed": float(x.min()),
           "max_observed": float(x.max()), "p05": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95))}
    if n > 1:
        sd = float(x.std(ddof=1)); out["std"] = sd
        h = stats.t.ppf(0.5 + confidence / 2, n - 1) * sd / np.sqrt(n)
        out["mean_ci_low"], out["mean_ci_high"] = float(x.mean() - h), float(x.mean() + h)
    return out


def bootstrap_ci(x, stat=np.median, n_boot: int = 2000, confidence: float = 0.95, seed: int = 0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)])
    a = (1 - confidence) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))

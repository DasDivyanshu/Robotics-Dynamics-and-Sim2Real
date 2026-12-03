"""Random (and correlated) uncertainty with physical validity enforced by rejection.

Correlation uses a Gaussian copula: z ~ N(0, R); normal/truncnormal use sigma*z (truncated at +-k sigma by
resampling), uniform uses the probability transform u = Phi(z) mapped to [-w, w]. Rejection of physically
invalid parameter sets changes the realised distribution slightly; the rejection count is reported.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import norm
from ..parameters import ManipulatorParameters, ParameterError
from .models import UNCERTAIN_PARAMETERS, apply_relative


@dataclass
class RandomUncertainty:
    """spread[name] = relative sigma (normal/truncnormal) or half-width w (uniform)."""
    spread: Dict[str, float]
    distribution: str = "truncnormal"          # 'uniform' | 'normal' | 'truncnormal'
    truncation_sigmas: float = 2.0
    correlation: Optional[np.ndarray] = None   # over the keys of ``spread`` in order
    couple_inertia: bool = False

    def __post_init__(self):
        if self.distribution not in ("uniform", "normal", "truncnormal"):
            raise ValueError("distribution must be uniform, normal or truncnormal")
        for k, v in self.spread.items():
            if k not in UNCERTAIN_PARAMETERS or v < 0:
                raise ValueError(f"bad spread for {k}")
        if self.correlation is not None:
            R = np.asarray(self.correlation, float); d = len(self.spread)
            if R.shape != (d, d) or not np.allclose(R, R.T) or np.any(np.linalg.eigvalsh(R) <= 0):
                raise ValueError("correlation must be a symmetric positive-definite (d x d) matrix")
            self.correlation = R

    def sample_deltas(self, n: int, rng: np.random.Generator) -> np.ndarray:
        names = list(self.spread); d = len(names)
        L = np.eye(d) if self.correlation is None else np.linalg.cholesky(self.correlation)
        sig = np.array([self.spread[k] for k in names])
        z = rng.standard_normal((n, d)) @ L.T
        if self.distribution == "truncnormal":
            bad = np.any(np.abs(z) > self.truncation_sigmas, axis=1)
            while bad.any():
                z[bad] = rng.standard_normal((bad.sum(), d)) @ L.T
                bad = np.any(np.abs(z) > self.truncation_sigmas, axis=1)
        if self.distribution == "uniform":
            return (2.0 * norm.cdf(z) - 1.0) * sig
        return z * sig


def sample_parameters(nominal: ManipulatorParameters, spec: RandomUncertainty, n: int, seed: int
                      ) -> Tuple[List[ManipulatorParameters], np.ndarray, dict]:
    """Return n valid parameter sets, their relative deltas (n, d), and diagnostics."""
    rng = np.random.default_rng(seed)
    names = list(spec.spread)
    params: List[ManipulatorParameters] = []; deltas: List[np.ndarray] = []
    rejected = 0; attempts = 0
    while len(params) < n:
        batch = spec.sample_deltas(max(n - len(params), 8), rng)
        for row in batch:
            attempts += 1
            if attempts > 200 * n:
                raise RuntimeError("too many invalid parameter draws; check spreads")
            try:
                p = apply_relative(nominal, dict(zip(names, row)), spec.couple_inertia)
            except ParameterError:
                rejected += 1; continue
            params.append(p); deltas.append(row)
            if len(params) == n:
                break
    return params, np.array(deltas), {"names": names, "seed": seed, "rejected": rejected, "attempts": attempts}

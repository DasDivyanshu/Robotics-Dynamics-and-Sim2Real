"""Deterministic, bounded and time-varying uncertainty (relative deviations of the plant from the nominal model).

Relative deviation d means  p_plant = p_nominal * (1 + d).
Optional physical coupling (``couple_inertia``): for a link of unchanged geometry but different density,
the inertia about the COM scales with mass, so I -> I (1 + d_m) unless I is given explicitly.
Every produced parameter set is validated (ManipulatorParameters raises ParameterError).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, Tuple
import numpy as np
from ..parameters import ManipulatorParameters

UNCERTAIN_PARAMETERS = ("m1", "m2", "c1", "c2", "I1", "I2", "b1", "b2")


def apply_relative(nominal: ManipulatorParameters, deltas: Dict[str, float],
                   couple_inertia: bool = False) -> ManipulatorParameters:
    unknown = set(deltas) - set(UNCERTAIN_PARAMETERS)
    if unknown:
        raise KeyError(f"unknown uncertain parameter(s): {sorted(unknown)}")
    d = dict(deltas)
    if couple_inertia:
        for k in (1, 2):
            if f"m{k}" in d and f"I{k}" not in d:
                d[f"I{k}"] = d[f"m{k}"]
    new = {name: getattr(nominal, name) * (1.0 + float(v)) for name, v in d.items()}
    return nominal.with_changes(**new)


@dataclass(frozen=True)
class BoundedUncertainty:
    """Each parameter varies uniformly within [lo, hi] relative bounds (a bounded-set model)."""
    bounds: Dict[str, Tuple[float, float]]

    def __post_init__(self):
        for k, (lo, hi) in self.bounds.items():
            if k not in UNCERTAIN_PARAMETERS or lo > hi:
                raise ValueError(f"bad bound for {k}: ({lo}, {hi})")

    def sample(self, nominal, rng: np.random.Generator, couple_inertia=False):
        d = {k: rng.uniform(lo, hi) for k, (lo, hi) in self.bounds.items()}
        return apply_relative(nominal, d, couple_inertia), d

    def corners(self, nominal, couple_inertia=False):
        """All 2^n vertex parameter sets (worst cases of a *monotone* metric lie at vertices; not guaranteed otherwise)."""
        import itertools
        names = list(self.bounds)
        out = []
        for combo in itertools.product(*[self.bounds[k] for k in names]):
            d = dict(zip(names, combo)); out.append((apply_relative(nominal, d, couple_inertia), d))
        return out


def time_varying(nominal: ManipulatorParameters, name: str, kind: str, delta: float,
                 t_start: float = 0.0, duration: float = 1.0, freq_hz: float = 1.0
                 ) -> Callable[[float], ManipulatorParameters]:
    """Plant parameter schedule t -> parameters.

    kind='step': jumps by delta at t_start (abrupt);  'ramp': linear over [t_start, t_start+duration] (gradual);
    'sinusoid': delta*sin(2 pi f (t-t_start)) after t_start (periodic). Energy balance does not hold
    across parameter changes (the change does work not accounted for).
    """
    if name not in UNCERTAIN_PARAMETERS:
        raise KeyError(name)
    base = getattr(nominal, name)

    def factor(t):
        if kind == "step":
            return delta if t >= t_start else 0.0
        if kind == "ramp":
            return delta * min(max((t - t_start) / duration, 0.0), 1.0)
        if kind == "sinusoid":
            return delta * np.sin(2 * np.pi * freq_hz * (t - t_start)) if t >= t_start else 0.0
        raise ValueError("kind must be 'step', 'ramp' or 'sinusoid'")

    def schedule(t: float) -> ManipulatorParameters:
        return nominal.with_changes(**{name: base * (1.0 + factor(t))})
    return schedule

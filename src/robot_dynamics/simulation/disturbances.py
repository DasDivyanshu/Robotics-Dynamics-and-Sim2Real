"""External generalized-force disturbances tau_ext(t) (held constant over each control interval)."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence
import numpy as np


@dataclass(frozen=True)
class StepDisturbance:
    torque: Sequence[float]
    t_on: float
    t_off: Optional[float] = None

    def __call__(self, t: float) -> np.ndarray:
        on = t >= self.t_on and (self.t_off is None or t < self.t_off)
        return np.asarray(self.torque, float) if on else np.zeros(2)


@dataclass(frozen=True)
class PulseDisturbance:
    torque: Sequence[float]
    t_on: float
    width: float

    def __call__(self, t: float) -> np.ndarray:
        return np.asarray(self.torque, float) if self.t_on <= t < self.t_on + self.width else np.zeros(2)


@dataclass(frozen=True)
class SinusoidalDisturbance:
    amplitude: Sequence[float]
    freq_hz: float
    t_on: float = 0.0

    def __call__(self, t: float) -> np.ndarray:
        if t < self.t_on:
            return np.zeros(2)
        return np.asarray(self.amplitude, float) * np.sin(2 * np.pi * self.freq_hz * (t - self.t_on))

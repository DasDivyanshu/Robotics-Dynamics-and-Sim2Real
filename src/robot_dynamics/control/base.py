"""Controller interface. Controllers see only measured (q, qd) and the reference."""
from __future__ import annotations
from typing import Dict
import numpy as np


class Controller:
    name = "controller"

    def reset(self, t0: float, q0: np.ndarray, qd0: np.ndarray) -> None:
        pass

    def compute(self, t: float, q: np.ndarray, qd: np.ndarray, ref, dt: float) -> np.ndarray:
        raise NotImplementedError

    def state(self) -> Dict[str, np.ndarray]:
        return {}


class OpenLoopTorque(Controller):
    """Applies tau(t) from a function of time (no feedback). Useful for dynamics/energy experiments."""
    name = "open_loop"

    def __init__(self, fn):
        self.fn = fn

    def compute(self, t, q, qd, ref, dt):
        return np.asarray(self.fn(t), dtype=float)

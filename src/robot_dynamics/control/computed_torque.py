"""Computed-torque (inverse-dynamics) control using the NOMINAL model.

tau = M^(q) (qdd_d + Kd (qd_d - qd) + Kp (q_d - q)) + C^(q,qd) qd + G^(q) + F^(qd)
With an exact model the error obeys e'' + Kd e' + Kp e = 0 (decoupled, linear).
With a mismatched model the residual (M^-1 M^ - I) a + M^-1 (h^ - h) acts as a disturbance.
"""
from __future__ import annotations
from typing import Sequence
import numpy as np
from ..dynamics.equations import inverse_dynamics
from ..parameters import ManipulatorParameters
from .base import Controller


class ComputedTorqueController(Controller):
    name = "computed_torque"

    def __init__(self, nominal: ManipulatorParameters, kp: Sequence[float], kd: Sequence[float],
                 include_friction: bool = True):
        self.nominal = nominal if include_friction else nominal.with_changes(b1=0.0, b2=0.0)
        self.kp, self.kd = np.asarray(kp, float), np.asarray(kd, float)
        if np.any(self.kp < 0) or np.any(self.kd < 0):
            raise ValueError("gains must be non-negative")

    def compute(self, t, q, qd, ref, dt):
        qr, qdr, qddr = ref
        a = qddr + self.kd * (qdr - qd) + self.kp * (qr - q)
        return inverse_dynamics(q, qd, a, self.nominal)

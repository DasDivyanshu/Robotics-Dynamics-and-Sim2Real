"""Joint-space PID with filtered derivative, integral clamp and conditional-integration anti-windup.

u = Kp e + Ki integral(e) + Kd d_f,   e = q_d - q,   ed = qd_d - qd (measured velocity assumed),
d_f' = (ed - d_f) / tau_f   (first-order low-pass, discretized as d_f += dt/(tau_f+dt) (ed - d_f)).
Anti-windup (conditional integration): when |u| exceeds ``torque_limit`` on a joint and the error
would push the output further into saturation, that joint's integrator is frozen.
The controller returns the *unsaturated* command; the actuator model clips it.
"""
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
from .base import Controller


class PIDController(Controller):
    name = "pid"

    def __init__(self, kp: Sequence[float], ki: Sequence[float], kd: Sequence[float],
                 derivative_filter_tau: float = 0.01, integral_limit: Optional[Sequence[float]] = None,
                 torque_limit: Optional[Sequence[float]] = None, anti_windup: bool = True):
        self.kp, self.ki, self.kd = (np.asarray(x, float) for x in (kp, ki, kd))
        if np.any(self.kp < 0) or np.any(self.ki < 0) or np.any(self.kd < 0):
            raise ValueError("gains must be non-negative")
        if derivative_filter_tau < 0:
            raise ValueError("derivative_filter_tau must be >= 0")
        self.tau_f = derivative_filter_tau
        self.i_lim = None if integral_limit is None else np.asarray(integral_limit, float)
        self.u_lim = None if torque_limit is None else np.asarray(torque_limit, float)
        self.anti_windup = anti_windup
        self.reset(0.0, np.zeros(2), np.zeros(2))

    def reset(self, t0, q0, qd0):
        self._i = np.zeros(2)
        self._df = None

    def compute(self, t, q, qd, ref, dt):
        qr, qdr, _ = ref
        e, ed = qr - q, qdr - qd
        alpha = 1.0 if self.tau_f == 0 else dt / (self.tau_f + dt)
        self._df = ed.copy() if self._df is None else self._df + alpha * (ed - self._df)
        u = self.kp * e + self.ki * self._i + self.kd * self._df
        integrate = np.ones(2, dtype=bool)
        if self.anti_windup and self.u_lim is not None:
            over = np.abs(u) > self.u_lim
            integrate = ~(over & (np.sign(e) == np.sign(u)))
        self._i = self._i + np.where(integrate, e * dt, 0.0)
        if self.i_lim is not None:
            self._i = np.clip(self._i, -self.i_lim, self.i_lim)
        return u

    def state(self):
        return {"integral": self._i.copy()}

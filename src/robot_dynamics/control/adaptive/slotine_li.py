"""Slotine-Li adaptive manipulator controller (Slotine & Li, Int. J. Robotics Research, 1987).

With e = q - q_d, Lambda > 0:
  qr' = qd_d - Lambda e,  qr'' = qdd_d - Lambda e',  s = qd - qr' = e' + Lambda e
  tau = Y(q, qd, qr', qr'') theta_hat - K s
  theta_hat' = -Gamma Y^T s,   Gamma = Gamma^T > 0
Lyapunov function V = 1/2 s^T M s + 1/2 theta~^T Gamma^-1 theta~ (theta~ = theta_hat - theta). Using
M' - 2C skew-symmetric, the closed loop M s' + C s = Y theta~ - (K + B) s gives
V' = -s^T (K + B) s <= 0 (B = true viscous friction, PSD). Hence s, theta~ bounded and, by Barbalat's
lemma, s -> 0 and e -> 0 (tracking convergence) -- NOT parameter convergence, which additionally needs
persistent excitation of Y.
Projection: theta_hat is clipped to a box [lower, upper]; if the true theta lies in the box this is a
convex projection and preserves V' <= 0. Guarantees assume no torque saturation, no unmodelled dynamics,
continuous time (here: forward-Euler adaptation at the control rate).
"""
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
from ...parameters import ManipulatorParameters
from ..base import Controller
from .regressor import params_to_theta, regressor


class SlotineLiController(Controller):
    name = "slotine_li_adaptive"

    def __init__(self, nominal: ManipulatorParameters, lam: Sequence[float], k: Sequence[float],
                 gamma: Sequence[float], lower: Optional[Sequence[float]] = None,
                 upper: Optional[Sequence[float]] = None):
        self.theta0 = params_to_theta(nominal)
        self.lam, self.k = np.asarray(lam, float), np.asarray(k, float)
        self.gamma = np.asarray(gamma, float)          # diagonal of Gamma (>= 0; 0 freezes adaptation)
        if self.lam.shape != (2,) or self.k.shape != (2,) or self.gamma.shape != (7,):
            raise ValueError("lam, k need 2 entries; gamma needs 7")
        if np.any(self.lam <= 0) or np.any(self.k < 0) or np.any(self.gamma < 0):
            raise ValueError("require lam > 0, k >= 0, gamma >= 0")
        self.lower = np.asarray(lower, float) if lower is not None else np.r_[0.05 * self.theta0[:5], 0.0, 0.0]
        self.upper = np.asarray(upper, float) if upper is not None else np.r_[20.0 * self.theta0[:5], 50.0, 50.0]
        self.reset(0.0, np.zeros(2), np.zeros(2))

    def reset(self, t0, q0, qd0):
        self.theta_hat = self.theta0.copy()
        self._s = np.zeros(2)

    def compute(self, t, q, qd, ref, dt):
        qr, qdr, qddr = ref
        e, ed = q - qr, qd - qdr
        v = qdr - self.lam * e
        a = qddr - self.lam * ed
        s = qd - v
        Y = regressor(q, qd, v, a)
        tau = Y @ self.theta_hat - self.k * s
        self.theta_hat = np.clip(self.theta_hat - dt * self.gamma * (Y.T @ s), self.lower, self.upper)
        self._s = s
        return tau

    def state(self):
        return {"theta_hat": self.theta_hat.copy(), "s": self._s.copy()}

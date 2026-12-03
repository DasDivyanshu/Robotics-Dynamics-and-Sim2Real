"""Linear-in-parameters form of the 2R dynamics (base parameter vector).

tau = M(q) a + C(q,qd) v + G(q) + B v = Y(q, qd, v, a) theta,   theta in R^7:
  theta1 = I1 + I2 + m1 c1^2 + m2 (l1^2 + c2^2)
  theta2 = I2 + m2 c2^2
  theta3 = m2 l1 c2
  theta4 = (m1 c1 + m2 l1) g
  theta5 = m2 c2 g
  theta6 = b1, theta7 = b2
M11 = th1 + 2 th3 cos q2, M12 = th2 + th3 cos q2, M22 = th2, h = th3 sin q2.
These 5 inertial combinations are a minimal (base) set: the 7 physical inertial quantities
(m1, m2, c1, c2, I1, I2, l1) cannot all be recovered individually from them.
"""
from __future__ import annotations
import numpy as np
from ...parameters import ManipulatorParameters

THETA_NAMES = ("theta1", "theta2", "theta3", "theta4", "theta5", "b1", "b2")


def params_to_theta(p: ManipulatorParameters) -> np.ndarray:
    return np.array([p.I1 + p.I2 + p.m1 * p.c1**2 + p.m2 * (p.l1**2 + p.c2**2),
                     p.I2 + p.m2 * p.c2**2,
                     p.m2 * p.l1 * p.c2,
                     (p.m1 * p.c1 + p.m2 * p.l1) * p.g,
                     p.m2 * p.c2 * p.g,
                     p.b1, p.b2])


def theta_to_params_dict(theta) -> dict:
    return dict(zip(THETA_NAMES, map(float, theta)))


def regressor(q, qd, v, a) -> np.ndarray:
    """Y (2x7). v and a are the 'velocity' and 'acceleration' arguments of the model."""
    c2, s2 = np.cos(q[1]), np.sin(q[1])
    c1, c12 = np.cos(q[0]), np.cos(q[0] + q[1])
    return np.array([
        [a[0], a[1], 2 * c2 * a[0] + c2 * a[1] - s2 * (qd[1] * v[0] + (qd[0] + qd[1]) * v[1]), c1, c12, v[0], 0.0],
        [0.0, a[0] + a[1], c2 * a[0] + s2 * qd[0] * v[0], 0.0, c12, 0.0, v[1]]])

"""Coriolis/centrifugal matrix (Christoffel-symbol form), h = m2 l1 c2 sin q2.

With this choice Mdot - 2C is skew-symmetric (tested).
"""
from __future__ import annotations
import numpy as np
from ..parameters import ManipulatorParameters


def coriolis_matrix(q, qd, p: ManipulatorParameters) -> np.ndarray:
    h = p.m2 * p.l1 * p.c2 * np.sin(q[1])
    return np.array([[-h * qd[1], -h * (qd[0] + qd[1])],
                     [h * qd[0], 0.0]])


def coriolis_vector(q, qd, p: ManipulatorParameters) -> np.ndarray:
    """C(q,qd) qd computed from the closed form (independent of the matrix)."""
    h = p.m2 * p.l1 * p.c2 * np.sin(q[1])
    return np.array([-h * (2 * qd[0] * qd[1] + qd[1] ** 2), h * qd[0] ** 2])

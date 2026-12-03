"""Gravity generalized forces G(q) = dV/dq (y up, V = 0 at the base height)."""
from __future__ import annotations
import numpy as np
from ..parameters import ManipulatorParameters


def gravity_vector(q, p: ManipulatorParameters) -> np.ndarray:
    c1, c12 = np.cos(q[0]), np.cos(q[0] + q[1])
    return np.array([(p.m1 * p.c1 + p.m2 * p.l1) * p.g * c1 + p.m2 * p.c2 * p.g * c12,
                     p.m2 * p.c2 * p.g * c12])

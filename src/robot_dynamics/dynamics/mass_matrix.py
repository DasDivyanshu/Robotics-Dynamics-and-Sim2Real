"""Mass matrix M(q); derivation in research/mathematical_model.md (verified by SymPy)."""
from __future__ import annotations
import numpy as np
from ..parameters import ManipulatorParameters


def mass_matrix(q, p: ManipulatorParameters) -> np.ndarray:
    c2 = np.cos(q[1])
    m12 = p.I2 + p.m2 * (p.c2**2 + p.l1 * p.c2 * c2)
    m11 = p.I1 + p.I2 + p.m1 * p.c1**2 + p.m2 * (p.l1**2 + p.c2**2 + 2 * p.l1 * p.c2 * c2)
    m22 = p.I2 + p.m2 * p.c2**2
    return np.array([[m11, m12], [m12, m22]])

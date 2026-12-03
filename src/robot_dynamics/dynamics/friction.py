"""Joint friction F(qd).

Baseline (viscous): F = B qd, B = diag(b1, b2).
Optional Coulomb term, regularized: F_c * tanh(qd / eps). The true Coulomb law
sign(qd) is discontinuous at qd = 0; tanh replaces it by a smooth function with
a boundary layer of width ~eps [rad/s], which makes the ODE integrable but means
static friction (stiction) is NOT modelled and the joint creeps slightly under
small loads. Dissipation F.qd >= 0 is preserved.
"""
from __future__ import annotations
from typing import Optional
import numpy as np
from ..parameters import ManipulatorParameters


def friction_vector(qd, p: ManipulatorParameters, coulomb: Optional[np.ndarray] = None,
                    eps: float = 1e-2) -> np.ndarray:
    qd = np.asarray(qd, dtype=float)
    f = np.array([p.b1, p.b2]) * qd
    if coulomb is not None:
        if eps <= 0:
            raise ValueError("eps must be > 0")
        f = f + np.asarray(coulomb, dtype=float) * np.tanh(qd / eps)
    return f

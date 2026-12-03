"""M(q) qdd + C(q,qd) qd + G(q) + F(qd) = tau (+ tau_ext)."""
from __future__ import annotations
import numpy as np
from ..parameters import ManipulatorParameters
from .mass_matrix import mass_matrix
from .coriolis import coriolis_vector
from .gravity import gravity_vector
from .friction import friction_vector


def inverse_dynamics(q, qd, qdd, p: ManipulatorParameters, coulomb=None, coulomb_eps: float = 1e-2) -> np.ndarray:
    """Torque required to produce qdd (including friction)."""
    return (mass_matrix(q, p) @ np.asarray(qdd, float) + coriolis_vector(q, qd, p)
            + gravity_vector(q, p) + friction_vector(qd, p, coulomb, coulomb_eps))


def forward_dynamics(q, qd, tau, p: ManipulatorParameters, tau_ext=None, coulomb=None,
                     coulomb_eps: float = 1e-2) -> np.ndarray:
    """Joint accelerations. tau_ext: external generalized force acting on the joints."""
    rhs = (np.asarray(tau, float) - coriolis_vector(q, qd, p)
           - gravity_vector(q, p) - friction_vector(qd, p, coulomb, coulomb_eps))
    if tau_ext is not None:
        rhs = rhs + np.asarray(tau_ext, float)
    return np.linalg.solve(mass_matrix(q, p), rhs)

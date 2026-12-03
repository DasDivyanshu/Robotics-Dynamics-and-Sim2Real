"""Energies. T = 1/2 qd^T M qd; V = (m1 c1 + m2 l1) g sin q1 + m2 c2 g sin(q1+q2)."""
from __future__ import annotations
import numpy as np
from ..parameters import ManipulatorParameters
from .mass_matrix import mass_matrix


def kinetic_energy(q, qd, p: ManipulatorParameters) -> float:
    qd = np.asarray(qd, dtype=float)
    return float(0.5 * qd @ mass_matrix(q, p) @ qd)


def potential_energy(q, p: ManipulatorParameters) -> float:
    return float((p.m1 * p.c1 + p.m2 * p.l1) * p.g * np.sin(q[0])
                 + p.m2 * p.c2 * p.g * np.sin(q[0] + q[1]))


def mechanical_energy(q, qd, p: ManipulatorParameters) -> float:
    return kinetic_energy(q, qd, p) + potential_energy(q, p)

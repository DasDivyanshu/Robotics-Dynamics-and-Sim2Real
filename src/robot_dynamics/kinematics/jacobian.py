"""Planar position Jacobian J(q) (2x2): xdot_E = J(q) qdot."""
from __future__ import annotations
import numpy as np


def jacobian(q, l1: float, l2: float) -> np.ndarray:
    q1, q2 = float(q[0]), float(q[1])
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
    return np.array([[-l1 * s1 - l2 * s12, -l2 * s12],
                     [l1 * c1 + l2 * c12, l2 * c12]])


def manipulability(q, l1: float, l2: float) -> float:
    """Yoshikawa measure sqrt(det(J J^T)) = |det J| = l1 l2 |sin q2|."""
    return float(abs(np.linalg.det(jacobian(q, l1, l2))))


def is_singular(q, l1: float, l2: float, tol: float = 1e-9) -> bool:
    return manipulability(q, l1, l2) < tol


def jacobian_dot(q, qd, l1: float, l2: float) -> np.ndarray:
    """Time derivative of J along (q, qd): needed for Cartesian accelerations."""
    q1, q2 = float(q[0]), float(q[1])
    w1, w12 = float(qd[0]), float(qd[0]) + float(qd[1])
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
    return np.array([[-l1 * c1 * w1 - l2 * c12 * w12, -l2 * c12 * w12],
                     [-l1 * s1 * w1 - l2 * s12 * w12, -l2 * s12 * w12]])

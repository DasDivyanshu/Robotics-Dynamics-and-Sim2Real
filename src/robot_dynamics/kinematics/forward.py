"""Forward kinematics: x_E = l1 cos q1 + l2 cos(q1+q2), y_E likewise with sin."""
from __future__ import annotations
import numpy as np


def end_effector_position(q, l1: float, l2: float) -> np.ndarray:
    q1, q2 = float(q[0]), float(q[1])
    return np.array([l1 * np.cos(q1) + l2 * np.cos(q1 + q2),
                     l1 * np.sin(q1) + l2 * np.sin(q1 + q2)])


def forward_kinematics(q, l1: float, l2: float) -> np.ndarray:
    """Return [x_E, y_E, phi] with phi = q1 + q2 the tool orientation [rad]."""
    p = end_effector_position(q, l1, l2)
    return np.array([p[0], p[1], float(q[0]) + float(q[1])])


def link_positions(q, l1: float, l2: float) -> np.ndarray:
    """Joint/tip positions as a (3, 2) array: base, elbow, end effector."""
    q1 = float(q[0])
    elbow = np.array([l1 * np.cos(q1), l1 * np.sin(q1)])
    return np.vstack([[0.0, 0.0], elbow, end_effector_position(q, l1, l2)])

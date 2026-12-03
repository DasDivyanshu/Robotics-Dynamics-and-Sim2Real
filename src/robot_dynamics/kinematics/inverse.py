"""Analytic inverse kinematics with explicit reachability/singularity errors.

Elbow convention (y up, q2 relative): q2 > 0 is "elbow-down" (elbow below the
shoulder-wrist line for a rightward arm), q2 < 0 is "elbow-up".
"""
from __future__ import annotations
import numpy as np


class ReachabilityError(ValueError):
    """Target lies outside the annular workspace |l1-l2| <= r <= l1+l2."""


class SingularityError(ValueError):
    """Solution is not unique (target at base with l1 == l2)."""


def inverse_kinematics(x: float, y: float, l1: float, l2: float,
                       elbow: str = "up", tol: float = 1e-9) -> np.ndarray:
    if elbow not in ("up", "down"):
        raise ValueError("elbow must be 'up' or 'down'")
    if not (np.isfinite(x) and np.isfinite(y)):
        raise ValueError("target must be finite")
    r2 = x * x + y * y
    r = np.sqrt(r2)
    r_min, r_max = abs(l1 - l2), l1 + l2
    if r > r_max + tol or r < r_min - tol:
        raise ReachabilityError(
            f"target ({x:.6g}, {y:.6g}) at radius {r:.6g} is outside the "
            f"workspace [{r_min:.6g}, {r_max:.6g}]")
    if r < tol:
        raise SingularityError("target at the base with l1 == l2: q1 is arbitrary")
    D = (r2 - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    D = float(np.clip(D, -1.0, 1.0))  # only tolerance-level excursions reach here
    q2 = np.arccos(D)
    if elbow == "up":
        q2 = -q2
    q1 = np.arctan2(y, x) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
    return np.array([q1, q2])

"""Actuator model: symmetric per-joint torque saturation (no motor dynamics, no electrical model)."""
from __future__ import annotations
import numpy as np


def saturate(tau, limit):
    """Return (clipped torque, boolean saturation flags). ``limit`` None -> no limit."""
    tau = np.asarray(tau, dtype=float)
    if limit is None:
        return tau, np.zeros(tau.shape, dtype=bool)
    lim = np.asarray(limit, dtype=float)
    if np.any(lim <= 0):
        raise ValueError("torque limits must be > 0")
    clipped = np.clip(tau, -lim, lim)
    return clipped, np.abs(tau) > lim

"""Performance metrics. Conventions are explicit; not every metric applies to every experiment.

Aggregate joint error: ``rmse`` = sqrt(mean over time AND joints of e^2) (equal joint weighting,
joints in rad). Per-joint values are also returned.
J_tau = integral tau^T tau dt  [N^2 m^2 s]   -- squared-torque control effort (NOT energy).
W = integral tau^T qd dt [J]                -- actuator mechanical work, signed. No electrical model.
"""
from __future__ import annotations
from typing import Dict
import numpy as np
from ..state import SimulationResult


def _trapz(y, t):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t)))


def settling_time(t, err, band: float, hold: float, t_start: float = 0.0) -> float:
    """Earliest t_s >= t_start after which |err| <= band for the REST of the record.

    Returns NaN (undefined) if the error is outside the band at the final sample or if less than
    ``hold`` seconds of record remain after t_s. ``err`` may be (N,) or (N, n_joints) (max over joints).
    """
    err = np.abs(np.asarray(err, float))
    if err.ndim > 1:
        err = err.max(axis=1)
    mask = t >= t_start
    tt, ee = t[mask], err[mask]
    bad = np.where(ee > band)[0]
    if len(bad) == 0:
        return float(tt[0])
    last = bad[-1]
    if last == len(tt) - 1:
        return float("nan")
    ts = tt[last + 1]
    return float(ts) if tt[-1] - ts >= hold else float("nan")


def overshoot(q_joint, q_start: float, q_target: float) -> float:
    """Fractional overshoot beyond the target for a step-like move (only meaningful for point-to-point)."""
    span = q_target - q_start
    if abs(span) < 1e-12:
        raise ValueError("overshoot undefined for zero-length move")
    return float(max(0.0, np.max((np.asarray(q_joint) - q_target) * np.sign(span))) / abs(span))


def tracking_metrics(res: SimulationResult, t_skip: float = 0.0) -> Dict[str, float]:
    m = res.t >= t_skip
    e = res.error[m]
    out: Dict[str, float] = {
        "rmse": float(np.sqrt(np.mean(e**2))), "mae": float(np.mean(np.abs(e))),
        "max_abs_error": float(np.max(np.abs(e)))}
    for j in range(2):
        out[f"rmse_j{j+1}"] = float(np.sqrt(np.mean(e[:, j] ** 2)))
        out[f"mae_j{j+1}"] = float(np.mean(np.abs(e[:, j])))
        out[f"max_abs_error_j{j+1}"] = float(np.max(np.abs(e[:, j])))
    d = (res.ee_pos_ref - res.ee_pos)[m]
    dn = np.linalg.norm(d, axis=1)
    out["ee_rmse"] = float(np.sqrt(np.mean(dn**2)))
    out["ee_max_error"] = float(np.max(dn))
    return out


def dynamic_metrics(res: SimulationResult) -> Dict[str, float]:
    dt = np.diff(res.t)
    sat_any = res.saturated.any(axis=1)
    return {
        "peak_qd": float(np.max(np.abs(res.qd))), "peak_qdd": float(np.max(np.abs(res.qdd))),
        "peak_tau": float(np.max(np.abs(res.tau_applied))),
        "sat_duration": float(np.sum(dt * sat_any[:-1])),
        "sat_fraction": float(np.mean(sat_any)),
    }


def energy_control_metrics(res: SimulationResult) -> Dict[str, float]:
    tau2 = np.einsum("ij,ij->i", res.tau_applied, res.tau_applied)
    return {
        "J_tau": _trapz(tau2, res.t),
        "work_actuator": float(res.work_actuator[-1]),
        "work_friction": float(res.work_friction[-1]),
        "work_external": float(res.work_external[-1]),
        "energy_change": float(res.energy[-1] - res.energy[0]),
        "energy_balance_residual_max": float(np.max(np.abs(res.energy_balance_residual))),
        "kinetic_max": float(np.max(res.kinetic)), "potential_range": float(np.ptp(res.potential)),
        "energy_max": float(np.max(res.energy)),
    }


def all_metrics(res: SimulationResult, t_skip: float = 0.0) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if res.q_ref is not None:
        out.update(tracking_metrics(res, t_skip))
    out.update(dynamic_metrics(res))
    out.update(energy_control_metrics(res))
    return out

"""Reference trajectories: each is a callable t -> (q_d, qd_d, qdd_d) with analytic derivatives.

* sinusoidal:        q = q0 + A sin(2 pi f t + phi)
* multisine:         q = q0 + sum_k A_k sin(2 pi f_k t + phi_k)
* quintic p2p:       q = q_a + s(tau)(q_b - q_a), s = 10 tau^3 - 15 tau^4 + 6 tau^5, tau = (t-t0)/T clipped to [0,1]
                     (zero velocity and acceleration at both ends: C^2 at the joins)
* Cartesian line:    x(t) = p_a + s(tau)(p_b - p_a); joint values by analytic IK on a fixed elbow branch,
                     qd = J^-1 xd,  qdd = J^-1 (xdd - Jdot qd)
"""
from __future__ import annotations
from typing import Callable, Sequence, Tuple
import numpy as np
from .kinematics.inverse import inverse_kinematics
from .kinematics.jacobian import jacobian, jacobian_dot

Trajectory = Callable[[float], Tuple[np.ndarray, np.ndarray, np.ndarray]]


def hold(q) -> Trajectory:
    q = np.asarray(q, float)
    return lambda t: (q.copy(), np.zeros(2), np.zeros(2))


def sinusoidal(q0: Sequence[float], amplitude: Sequence[float], freq_hz: float, phase: float = 0.0) -> Trajectory:
    q0, A = np.asarray(q0, float), np.asarray(amplitude, float)
    w = 2 * np.pi * freq_hz

    def traj(t):
        a = w * t + phase
        return q0 + A * np.sin(a), A * w * np.cos(a), -A * w**2 * np.sin(a)
    return traj


def multisine(q0, amplitudes, freqs_hz, phases=None) -> Trajectory:
    q0 = np.asarray(q0, float); A = np.atleast_2d(np.asarray(amplitudes, float)); f = np.asarray(freqs_hz, float)
    if A.shape != (len(f), 2):
        raise ValueError("amplitudes must be (n_freq, 2)")
    ph = np.zeros(len(f)) if phases is None else np.asarray(phases, float)
    w = 2 * np.pi * f

    def traj(t):
        a = w * t + ph
        return (q0 + (A * np.sin(a)[:, None]).sum(0), (A * (w * np.cos(a))[:, None]).sum(0),
                -(A * (w**2 * np.sin(a))[:, None]).sum(0))
    return traj


def _quintic(tau):
    tau = min(max(tau, 0.0), 1.0)
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    ds = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
    dds = 60 * tau - 180 * tau**2 + 120 * tau**3
    return s, ds, dds


def quintic_point_to_point(q_start, q_end, duration: float, t_start: float = 0.0) -> Trajectory:
    if duration <= 0:
        raise ValueError("duration must be > 0")
    qa, qb = np.asarray(q_start, float), np.asarray(q_end, float)

    def traj(t):
        tau = (t - t_start) / duration
        s, ds, dds = _quintic(tau)
        inside = 0.0 <= tau <= 1.0
        return qa + s * (qb - qa), (ds / duration if inside else 0.0) * (qb - qa), (dds / duration**2 if inside else 0.0) * (qb - qa)
    return traj


def cartesian_line(p_start, p_end, duration: float, l1: float, l2: float, elbow: str = "up",
                   t_start: float = 0.0, singularity_tol: float = 1e-3) -> Trajectory:
    pa, pb = np.asarray(p_start, float), np.asarray(p_end, float)
    inside_check = [inverse_kinematics(*pa, l1, l2, elbow), inverse_kinematics(*pb, l1, l2, elbow)]  # validates reachability
    del inside_check

    def traj(t):
        tau = (t - t_start) / duration
        s, ds, dds = _quintic(tau)
        inside = 0.0 <= tau <= 1.0
        d = pb - pa
        x = pa + s * d
        xd = (ds / duration if inside else 0.0) * d
        xdd = (dds / duration**2 if inside else 0.0) * d
        q = inverse_kinematics(x[0], x[1], l1, l2, elbow)
        J = jacobian(q, l1, l2)
        if abs(np.linalg.det(J)) < singularity_tol * l1 * l2:
            raise ValueError("Cartesian path passes too close to a singularity")
        qd = np.linalg.solve(J, xd)
        qdd = np.linalg.solve(J, xdd - jacobian_dot(q, qd, l1, l2) @ qd)
        return q, qd, qdd
    return traj

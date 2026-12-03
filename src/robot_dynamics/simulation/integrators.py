"""Fixed-step integrators for q'' = a(t, q, qd), plus the names of supported SciPy methods.

All fixed-step schemes are written for the second-order form; the torque is held
constant inside ``acc`` over a step (zero-order hold).

* explicit Euler          q+ = q + h qd,        qd+ = qd + h a(t,q,qd)             (order 1)
* semi-implicit Euler     qd+ = qd + h a(t,q,qd), q+ = q + h qd+                   (order 1)
* RK4                     classical 4th order on x = [q, qd]                       (order 4)
"""
from __future__ import annotations

SCIPY_METHODS = ("RK45", "DOP853", "Radau", "LSODA", "BDF", "RK23")


def step_euler(acc, t, q, qd, h):
    return q + h * qd, qd + h * acc(t, q, qd)


def step_semi_implicit(acc, t, q, qd, h):
    qd_new = qd + h * acc(t, q, qd)
    return q + h * qd_new, qd_new


def step_rk4(acc, t, q, qd, h):
    k1q, k1v = qd, acc(t, q, qd)
    k2q, k2v = qd + 0.5 * h * k1v, acc(t + 0.5 * h, q + 0.5 * h * k1q, qd + 0.5 * h * k1v)
    k3q, k3v = qd + 0.5 * h * k2v, acc(t + 0.5 * h, q + 0.5 * h * k2q, qd + 0.5 * h * k2v)
    k4q, k4v = qd + h * k3v, acc(t + h, q + h * k3q, qd + h * k3v)
    return (q + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q),
            qd + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v))


FIXED_STEP_METHODS = {"euler": step_euler, "semi_implicit": step_semi_implicit, "rk4": step_rk4}

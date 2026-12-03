"""Simulation engine: plant + (optional) controller + reference -> SimulationResult.

The controller runs at the integration step (sampled-data, zero-order hold). The plant
is the *reference simulation model*; controllers only ever see measured q, qd.
"""
from __future__ import annotations

import platform
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Union

import numpy as np
import scipy
from scipy.integrate import solve_ivp

from ..dynamics.energy import kinetic_energy, potential_energy
from ..dynamics.equations import forward_dynamics
from ..dynamics.friction import friction_vector
from ..kinematics.forward import end_effector_position
from ..kinematics.jacobian import jacobian
from ..parameters import ManipulatorParameters
from ..state import SimulationResult
from .actuators import saturate
from .integrators import FIXED_STEP_METHODS, SCIPY_METHODS

ParamsLike = Union[ManipulatorParameters, Callable[[float], ManipulatorParameters]]


class SimulationDiverged(RuntimeError):
    """Raised when the state becomes non-finite or unphysically large."""

    def __init__(self, t: float, message: str = ""):
        super().__init__(message or f"simulation diverged at t = {t:.6g} s")
        self.t = t


@dataclass
class Plant:
    """Reference simulation model (what the 'real' system is in this study).

    parameters : fixed parameters, or a callable t -> parameters (time-varying plant).
    tau_limit  : per-joint symmetric torque limit [N m] or None.
    coulomb    : optional Coulomb friction magnitudes [N m] (regularized with tanh).
    disturbance: optional callable t -> tau_ext (2,).
    """

    parameters: ParamsLike
    tau_limit: Optional[Sequence[float]] = None
    coulomb: Optional[Sequence[float]] = None
    coulomb_eps: float = 1e-2
    disturbance: Optional[Callable[[float], np.ndarray]] = None

    def params_at(self, t: float) -> ManipulatorParameters:
        return self.parameters(t) if callable(self.parameters) else self.parameters

    def accel(self, t, q, qd, tau_total):
        return forward_dynamics(q, qd, tau_total, self.params_at(t),
                                coulomb=None if self.coulomb is None else np.asarray(self.coulomb, float),
                                coulomb_eps=self.coulomb_eps)

    def friction(self, t, qd):
        return friction_vector(qd, self.params_at(t),
                               None if self.coulomb is None else np.asarray(self.coulomb, float),
                               self.coulomb_eps)


def _versions() -> Dict[str, str]:
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}


def _assemble(plant: Plant, t, q, qd, tau_cmd, tau_app, tau_ext, sat, q_ref, qd_ref, qdd_ref,
              ctrl_state, meta, work_method: str) -> SimulationResult:
    n = len(t)
    p0 = plant.params_at(float(t[0]))
    qdd = np.empty((n, 2)); ee = np.empty((n, 2)); eev = np.empty((n, 2))
    T = np.empty(n); V = np.empty(n); Fq = np.empty(n)
    for k in range(n):
        p = plant.params_at(float(t[k]))
        qdd[k] = plant.accel(float(t[k]), q[k], qd[k], tau_app[k] + tau_ext[k])
        ee[k] = end_effector_position(q[k], p.l1, p.l2)
        eev[k] = jacobian(q[k], p.l1, p.l2) @ qd[k]
        T[k] = kinetic_energy(q[k], qd[k], p)
        V[k] = potential_energy(q[k], p)
        Fq[k] = plant.friction(float(t[k]), qd[k]) @ qd[k]
    dt_arr = np.diff(t)
    if work_method == "zoh":  # exact for piecewise-constant torque
        wa = np.concatenate([[0.0], np.cumsum(np.einsum("ij,ij->i", tau_app[:-1], np.diff(q, axis=0)))])
        we = np.concatenate([[0.0], np.cumsum(np.einsum("ij,ij->i", tau_ext[:-1], np.diff(q, axis=0)))])
    else:  # trapezoid on sampled power
        pa = np.einsum("ij,ij->i", tau_app, qd); pe = np.einsum("ij,ij->i", tau_ext, qd)
        wa = np.concatenate([[0.0], np.cumsum(0.5 * dt_arr * (pa[1:] + pa[:-1]))])
        we = np.concatenate([[0.0], np.cumsum(0.5 * dt_arr * (pe[1:] + pe[:-1]))])
    wf = np.concatenate([[0.0], np.cumsum(0.5 * dt_arr * (Fq[1:] + Fq[:-1]))])
    ee_ref = None
    if q_ref is not None:
        ee_ref = np.array([end_effector_position(qr, p0.l1, p0.l2) for qr in q_ref])
    meta = dict(meta); meta["versions"] = _versions(); meta["work_method"] = work_method
    return SimulationResult(t=t, q=q, qd=qd, qdd=qdd, tau_cmd=tau_cmd, tau_applied=tau_app,
                            tau_ext=tau_ext, saturated=sat, q_ref=q_ref, qd_ref=qd_ref, qdd_ref=qdd_ref,
                            ee_pos=ee, ee_vel=eev, ee_pos_ref=ee_ref, kinetic=T, potential=V,
                            energy=T + V, work_actuator=wa, work_external=we, work_friction=wf,
                            controller_state=ctrl_state, metadata=meta)


def simulate(plant: Plant, controller, reference: Optional[Callable], x0: Sequence[float],
             duration: float, dt: float, method: str = "rk4", rtol: float = 1e-8, atol: float = 1e-10,
             on_divergence: str = "raise", metadata: Optional[dict] = None) -> SimulationResult:
    """Closed-loop (or open-loop if controller is None -> zero torque) simulation.

    x0 = [q1, q2, qd1, qd2]. ``reference(t)`` returns (q_d, qd_d, qdd_d).
    method: 'euler', 'semi_implicit', 'rk4', or a SciPy method name (integrated per control interval;
    slower, used for solver comparisons).
    """
    if dt <= 0 or duration <= 0:
        raise ValueError("dt and duration must be > 0")
    if method not in FIXED_STEP_METHODS and method not in SCIPY_METHODS:
        raise ValueError(f"unknown method {method!r}")
    if on_divergence not in ("raise", "truncate"):
        raise ValueError("on_divergence must be 'raise' or 'truncate'")
    x0 = np.asarray(x0, dtype=float)
    if x0.shape != (4,) or not np.all(np.isfinite(x0)):
        raise ValueError("x0 must be 4 finite numbers [q1, q2, qd1, qd2]")
    n = int(round(duration / dt))
    q = np.empty((n + 1, 2)); qd = np.empty((n + 1, 2))
    tau_cmd = np.zeros((n + 1, 2)); tau_app = np.zeros((n + 1, 2)); tau_ext = np.zeros((n + 1, 2))
    sat = np.zeros((n + 1, 2), dtype=bool)
    have_ref = reference is not None
    q_ref = np.full((n + 1, 2), np.nan) if have_ref else None
    qd_ref = np.full((n + 1, 2), np.nan) if have_ref else None
    qdd_ref = np.full((n + 1, 2), np.nan) if have_ref else None
    ctrl_rec: Dict[str, list] = {}
    q[0], qd[0] = x0[:2], x0[2:]
    if controller is not None:
        controller.reset(0.0, q[0].copy(), qd[0].copy())
    step = FIXED_STEP_METHODS.get(method)
    diverged_at = None
    last = n
    for k in range(n):
        t = k * dt
        ref = None
        if have_ref:
            ref = reference(t)
            q_ref[k], qd_ref[k], qdd_ref[k] = ref
        if controller is not None:
            tau_cmd[k] = controller.compute(t, q[k], qd[k], ref, dt)
            for key, val in controller.state().items():
                ctrl_rec.setdefault(key, []).append(np.array(val, dtype=float))
        tau_app[k], sat[k] = saturate(tau_cmd[k], plant.tau_limit)
        if plant.disturbance is not None:
            tau_ext[k] = plant.disturbance(t)
        tau_tot = tau_app[k] + tau_ext[k]

        def acc(tt, qq, qqd, _tau=tau_tot):
            return plant.accel(tt, qq, qqd, _tau)

        if step is not None:
            q[k + 1], qd[k + 1] = step(acc, t, q[k], qd[k], dt)
        else:
            sol = solve_ivp(lambda tt, x: np.concatenate([x[2:], acc(tt, x[:2], x[2:])]),
                            (t, t + dt), np.concatenate([q[k], qd[k]]), method=method, rtol=rtol, atol=atol)
            if not sol.success:
                raise SimulationDiverged(t, f"SciPy {method} failed at t={t:.6g}: {sol.message}")
            q[k + 1], qd[k + 1] = sol.y[:2, -1], sol.y[2:, -1]
        if not (np.all(np.isfinite(q[k + 1])) and np.all(np.isfinite(qd[k + 1]))) or np.max(np.abs(qd[k + 1])) > 1e5:
            diverged_at = (k + 1) * dt
            last = k  # keep samples 0..k (state k+1 is invalid)
            break
    if diverged_at is not None:
        if on_divergence == "raise":
            raise SimulationDiverged(diverged_at)
        sl = slice(0, last + 1)
        tgrid = np.arange(last + 1) * dt
        arrs = [a[sl] if a is not None else None for a in
                (q, qd, tau_cmd, tau_app, tau_ext, sat, q_ref, qd_ref, qdd_ref)]
        q_, qd_, tc, ta, te, sa, qr, qdr, qddr = arrs
        ctrl_state = {k_: np.array(v[:last + 1]) for k_, v in ctrl_rec.items()}
    else:
        tgrid = np.arange(n + 1) * dt
        if have_ref:
            q_ref[n], qd_ref[n], qdd_ref[n] = reference(n * dt)
        tau_cmd[n], tau_app[n], tau_ext[n], sat[n] = tau_cmd[n - 1], tau_app[n - 1], tau_ext[n - 1], sat[n - 1]
        q_, qd_, tc, ta, te, sa, qr, qdr, qddr = q, qd, tau_cmd, tau_app, tau_ext, sat, q_ref, qd_ref, qdd_ref
        ctrl_state = {}
        for key, v in ctrl_rec.items():
            arr = np.array(v)
            ctrl_state[key] = np.concatenate([arr, arr[-1:]], axis=0)
    meta = {"solver": method, "dt": dt, "duration": duration, "rtol": rtol, "atol": atol,
            "x0": x0.tolist(), "tau_limit": None if plant.tau_limit is None else list(map(float, plant.tau_limit)),
            "controller": getattr(controller, "name", None), "diverged": diverged_at is not None,
            "diverged_at": diverged_at, "time_varying_parameters": callable(plant.parameters)}
    if not callable(plant.parameters):
        meta["plant_parameters"] = plant.parameters.as_dict()
    if metadata:
        meta.update(metadata)
    return _assemble(plant, tgrid, q_, qd_, tc, ta, te, sa, qr, qdr, qddr, ctrl_state, meta, "zoh")


def simulate_free_scipy(plant: Plant, x0: Sequence[float], duration: float, method: str = "DOP853",
                        rtol: float = 1e-10, atol: float = 1e-12, n_samples: int = 1001,
                        tau_fn: Optional[Callable[[float], np.ndarray]] = None,
                        metadata: Optional[dict] = None) -> SimulationResult:
    """Open-loop simulation with an adaptive SciPy solver over the whole interval.

    ``tau_fn(t)`` (default zero) is an open-loop torque. Work integrals use the trapezoid rule.
    """
    if method not in SCIPY_METHODS:
        raise ValueError(f"unknown SciPy method {method!r}")
    x0 = np.asarray(x0, dtype=float)
    fn = tau_fn or (lambda t: np.zeros(2))

    def f(t, x):
        return np.concatenate([x[2:], plant.accel(t, x[:2], x[2:], fn(t))])

    t_eval = np.linspace(0.0, duration, n_samples)
    sol = solve_ivp(f, (0.0, duration), x0, method=method, rtol=rtol, atol=atol, t_eval=t_eval)
    if not sol.success:
        raise SimulationDiverged(float(sol.t[-1]) if len(sol.t) else 0.0, f"SciPy {method}: {sol.message}")
    q, qd = sol.y[:2].T.copy(), sol.y[2:].T.copy()
    tau = np.array([fn(float(tt)) for tt in sol.t])
    z = np.zeros_like(tau)
    meta = {"solver": method, "rtol": rtol, "atol": atol, "duration": duration, "x0": x0.tolist(),
            "nfev": int(sol.nfev), "controller": None}
    if not callable(plant.parameters):
        meta["plant_parameters"] = plant.parameters.as_dict()
    if metadata:
        meta.update(metadata)
    return _assemble(plant, sol.t, q, qd, tau, tau, z, np.zeros(tau.shape, bool), None, None, None, {}, meta, "trapezoid")

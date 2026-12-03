"""Nominal robot, shared controller gains and standard references used by ALL experiments.

Gains were chosen once on the nominal matched model (CT: wn = 20 rad/s, critically damped; PID and
Slotine-Li gains set to give comparable matched-model tracking) and are NOT retuned per experiment.
That separates tuning from evaluation (see docs/experimental_methodology.md).
"""
from __future__ import annotations
from ..control import ComputedTorqueController, PIDController, SlotineLiController
from ..parameters import ManipulatorParameters
from ..trajectories import (hold, sinusoidal, multisine, quintic_point_to_point, cartesian_line)

L1, L2 = 0.5, 0.4
NOMINAL = ManipulatorParameters(l1=L1, l2=L2, m1=1.5, m2=1.0, c1=L1 / 2, c2=L2 / 2,
                                I1=1.5 * L1**2 / 12, I2=1.0 * L2**2 / 12, b1=0.2, b2=0.2)
TAU_LIMIT = (40.0, 40.0)
DT = 1e-3

PID_GAINS = dict(kp=[400, 200], ki=[800, 400], kd=[40, 20], derivative_filter_tau=0.01)
CT_GAINS = dict(kp=[400, 400], kd=[40, 40])
SL_GAINS = dict(lam=[10, 10], k=[20, 8], gamma=[5, 1, 1, 50, 10, 2, 2])
CONTROLLERS = ("pid", "computed_torque", "adaptive", "adaptive_frozen")


def make_controller(name: str, nominal: ManipulatorParameters = NOMINAL, tau_limit=None, **kw):
    if name == "pid":
        return PIDController(**{**PID_GAINS, **kw}, torque_limit=tau_limit)
    if name == "pid_no_aw":
        return PIDController(**{**PID_GAINS, **kw}, torque_limit=tau_limit, anti_windup=False)
    if name == "computed_torque":
        return ComputedTorqueController(nominal, **{**CT_GAINS, **kw})
    if name == "adaptive":
        return SlotineLiController(nominal, **{**SL_GAINS, **kw})
    if name == "adaptive_frozen":   # Gamma = 0: same control law, adaptation switched off (ablation)
        return SlotineLiController(nominal, **{**SL_GAINS, "gamma": [0] * 7, **kw})
    raise KeyError(name)


def reference(name: str):
    if name == "hold":
        return hold([0.5, 0.8])
    if name == "sine":
        return sinusoidal([0.5, 0.8], [0.6, 0.8], 0.5)
    if name == "sine_low":
        return sinusoidal([0.5, 0.8], [0.6, 0.8], 0.25)
    if name == "sine_high":
        return sinusoidal([0.5, 0.8], [0.3, 0.4], 1.0)
    if name == "multisine":
        return multisine([0.5, 0.8], [[0.4, 0.5], [0.2, 0.25], [0.1, 0.15]], [0.2, 0.55, 1.3], [0.0, 1.0, 2.0])
    if name == "p2p":
        return quintic_point_to_point([0.2, 0.2], [1.2, -0.6], 1.5, t_start=0.25)
    if name == "p2p_fast":
        return quintic_point_to_point([0.2, 0.2], [1.4, -0.6], 0.6, t_start=0.2)
    if name == "cartesian":
        return cartesian_line([0.55, 0.15], [0.25, 0.55], 1.5, L1, L2, "up", t_start=0.25)
    raise KeyError(name)


def mismatch(nominal: ManipulatorParameters, s: float) -> ManipulatorParameters:
    """Combined mismatch of level s: masses, inertias and viscous friction all scaled by (1+s)."""
    from ..uncertainty import apply_relative
    return apply_relative(nominal, {k: s for k in ("m1", "m2", "I1", "I2", "b1", "b2")})

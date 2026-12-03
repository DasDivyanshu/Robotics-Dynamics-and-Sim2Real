import numpy as np
import pytest
from helpers import NOMINAL, L1, L2
from robot_dynamics.simulation import Plant, simulate
from robot_dynamics.control import PIDController, ComputedTorqueController, SlotineLiController
from robot_dynamics.control.adaptive import regressor, params_to_theta
from robot_dynamics.dynamics import mass_matrix, coriolis_matrix, gravity_vector
from robot_dynamics.trajectories import (sinusoidal, multisine, quintic_point_to_point, cartesian_line, hold)
from robot_dynamics.analysis.metrics import all_metrics, settling_time, overshoot

REF = sinusoidal([0.5, 0.8], [0.6, 0.8], 0.5)
X0 = np.r_[REF(0)[0], REF(0)[1]]
GAINS = dict(kp=[400, 400], kd=[40, 40])


def _fd_check(traj, ts, h=1e-6, tol=1e-5):
    for t in ts:
        q, qd, qdd = traj(t)
        qdn = (traj(t + h)[0] - traj(t - h)[0]) / (2 * h)
        qddn = (traj(t + h)[1] - traj(t - h)[1]) / (2 * h)
        np.testing.assert_allclose(qd, qdn, atol=tol); np.testing.assert_allclose(qdd, qddn, atol=tol)


def test_trajectory_derivatives_consistent():
    _fd_check(REF, [0.1, 0.7, 1.9])
    _fd_check(multisine([0, 0], [[0.3, 0.2], [0.1, 0.4]], [0.3, 1.1], [0.2, 1.0]), [0.1, 0.9])
    _fd_check(quintic_point_to_point([0, 0], [1, -1], 1.0, 0.2), [0.25, 0.7, 1.1])
    _fd_check(cartesian_line([0.6, 0.2], [0.3, 0.5], 1.0, L1, L2, "up"), [0.1, 0.5, 0.9], tol=1e-4)


def test_quintic_boundary_conditions_and_cartesian_endpoints():
    tr = quintic_point_to_point([0, 0], [1, -1], 2.0, 0.5)
    for t in (0.0, 0.5, 2.5, 3.0):
        _, v, a = tr(t); assert np.allclose(v, 0) and np.allclose(a, 0)
    np.testing.assert_allclose(tr(2.5)[0], [1, -1])
    from robot_dynamics.kinematics import forward_kinematics
    cl = cartesian_line([0.6, 0.2], [0.3, 0.5], 1.0, L1, L2)
    np.testing.assert_allclose(forward_kinematics(cl(0.37)[0], L1, L2)[:2],
                               np.array([0.6, 0.2]) + (10 * .37**3 - 15 * .37**4 + 6 * .37**5) * np.array([-.3, .3]), atol=1e-12)


def test_cartesian_line_unreachable_and_singular():
    with pytest.raises(Exception):
        cartesian_line([0.6, 0.2], [2.0, 0.0], 1.0, L1, L2)
    with pytest.raises(ValueError):
        cartesian_line([0.5, 0.2], [0.8999999, 0.0], 1.0, L1, L2)(1.0)  # ends |sin q2| < 1e-3


def test_regressor_reproduces_dynamics():
    rng = np.random.default_rng(5)
    th = params_to_theta(NOMINAL)
    for _ in range(50):
        q, qd, v, a = (rng.uniform(-2, 2, 2) for _ in range(4))
        Y = regressor(q, qd, v, a)
        tau = (mass_matrix(q, NOMINAL) @ a + coriolis_matrix(q, qd, NOMINAL) @ v
               + gravity_vector(q, NOMINAL) + np.array([NOMINAL.b1, NOMINAL.b2]) * v)
        np.testing.assert_allclose(Y @ th, tau, atol=1e-10)


def test_computed_torque_matched_beats_mismatched():
    ctl = lambda: ComputedTorqueController(NOMINAL, **GAINS)
    matched = all_metrics(simulate(Plant(NOMINAL), ctl(), REF, X0, 2.0, 1e-3))
    bad = all_metrics(simulate(Plant(NOMINAL.with_changes(m1=1.95, m2=1.4)), ctl(), REF, X0, 2.0, 1e-3))
    assert matched["rmse"] < 5e-4 and bad["rmse"] > 20 * matched["rmse"]


def test_pid_tracks_and_saturation_flags():
    pid = PIDController([400, 200], [800, 400], [40, 20])
    r = simulate(Plant(NOMINAL), pid, REF, X0, 2.0, 1e-3)
    assert all_metrics(r)["rmse"] < 0.05
    pid2 = PIDController([400, 200], [800, 400], [40, 20])
    r2 = simulate(Plant(NOMINAL, tau_limit=[5, 5]), pid2, REF, X0, 2.0, 1e-3)
    m = all_metrics(r2)
    assert m["sat_fraction"] > 0.2 and m["peak_tau"] <= 5.0 + 1e-12 and np.all(np.abs(r2.tau_applied) <= 5 + 1e-12)


def test_pid_anti_windup_reduces_integrator():
    ref = quintic_point_to_point([0.2, 0.2], [1.5, -0.5], 0.4)
    x0 = np.r_[ref(0)[0], 0, 0]
    def run(aw):
        pid = PIDController([300, 200], [2000, 1500], [30, 20], torque_limit=[6, 6], anti_windup=aw)
        return simulate(Plant(NOMINAL, tau_limit=[6, 6]), pid, ref, x0, 2.0, 1e-3)
    on, off = run(True), run(False)
    assert np.max(np.abs(on.controller_state["integral"])) < 0.5 * np.max(np.abs(off.controller_state["integral"]))


def test_slotine_li_improves_over_frozen_parameters_and_is_lyapunov_decreasing():
    plant = NOMINAL.with_changes(m1=1.8, m2=1.3, b1=0.4, b2=0.4)
    mk = lambda g: SlotineLiController(NOMINAL, [10, 10], [20, 8], g)
    ad = simulate(Plant(plant), mk([5, 1, 1, 50, 10, 2, 2]), REF, X0, 6.0, 1e-3)
    fz = simulate(Plant(plant), mk([0] * 7), REF, X0, 6.0, 1e-3)
    assert all_metrics(ad)["rmse"] < 0.5 * all_metrics(fz)["rmse"]
    # Lyapunov function V = 1/2 s^T M s + 1/2 th~^T Gamma^-1 th~ should be (numerically) non-increasing
    from robot_dynamics.control.adaptive import params_to_theta as p2t
    gam = np.array([5, 1, 1, 50, 10, 2, 2.0]); th = p2t(plant)
    s = ad.controller_state["s"]; thh = ad.controller_state["theta_hat"]
    V = np.array([0.5 * s[k] @ mass_matrix(ad.q[k], plant) @ s[k] + 0.5 * np.sum((thh[k] - th) ** 2 / gam) for k in range(len(s))])
    assert V[-1] < V[0] and np.max(np.diff(V)) < 1e-3 * V[0]  # allow discretization/ZOH noise


def test_adaptive_tracking_convergence_is_not_parameter_convergence():
    """Hold reference: tracking error -> 0 but parameters need not converge (insufficient excitation)."""
    plant = NOMINAL.with_changes(m1=1.8, m2=1.3, b1=0.4, b2=0.4)
    ref = hold([0.5, 0.8])
    sl = SlotineLiController(NOMINAL, [10, 10], [20, 8], [5, 1, 1, 50, 10, 2, 2])
    r = simulate(Plant(plant), sl, ref, [0.5, 0.8, 0, 0], 8.0, 1e-3)
    from robot_dynamics.control.adaptive import params_to_theta as p2t
    assert np.max(np.abs(r.error[-1])) < 1e-3
    rel = np.abs(r.controller_state["theta_hat"][-1] - p2t(plant)) / p2t(plant)
    assert rel.max() > 0.1  # at least one parameter remains wrong


def test_gain_validation():
    with pytest.raises(ValueError):
        PIDController([-1, 1], [0, 0], [0, 0])
    with pytest.raises(ValueError):
        SlotineLiController(NOMINAL, [0, 1], [1, 1], [1] * 7)
    with pytest.raises(ValueError):
        SlotineLiController(NOMINAL, [1, 1], [1, 1], [1] * 5)


def test_settling_and_overshoot_definitions():
    t = np.linspace(0, 5, 501)
    e = np.exp(-2 * t)  # crosses 0.05 at t = ln(20)/2 = 1.498
    assert abs(settling_time(t, e, 0.05, 1.0) - 1.5) < 0.01
    assert np.isnan(settling_time(t, np.ones_like(t), 0.05, 1.0))        # never settles
    assert np.isnan(settling_time(t, e + (t > 4.8) * 1.0, 0.05, 1.0))    # leaves band at the end
    q = np.array([0, 0.5, 1.1, 1.05, 1.0]); assert abs(overshoot(q, 0.0, 1.0) - 0.1) < 1e-12
    with pytest.raises(ValueError):
        overshoot(q, 1.0, 1.0)

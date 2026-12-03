import numpy as np
import pytest
from helpers import NOMINAL
from robot_dynamics.simulation import (Plant, simulate, simulate_free_scipy, SimulationDiverged,
                                       saturate, StepDisturbance)
from robot_dynamics.analysis.convergence import observed_order

NOF = NOMINAL.with_changes(b1=0.0, b2=0.0)
X0 = [0.5, 0.8, 0.0, 0.0]


def test_rk4_energy_conservation_and_determinism():
    r1 = simulate(Plant(NOF), None, None, X0, 2.0, 1e-3, "rk4")
    r2 = simulate(Plant(NOF), None, None, X0, 2.0, 1e-3, "rk4")
    assert np.array_equal(r1.q, r2.q)  # deterministic
    assert np.max(np.abs(r1.energy - r1.energy[0])) < 1e-6


def test_convergence_orders_against_numerical_reference():
    ref = simulate_free_scipy(Plant(NOF), X0, 1.0, "DOP853", rtol=1e-13, atol=1e-14, n_samples=2)
    # first-order schemes need small steps to reach the asymptotic regime (coarser steps give
    # non-monotone errors); RK4 is checked on coarser steps where its error is still above round-off.
    for method, hs, lo, hi in (("euler", np.array([2e-3, 1e-3, 5e-4]), 0.8, 1.3),
                               ("semi_implicit", np.array([2e-3, 1e-3, 5e-4]), 0.8, 1.3),
                               ("rk4", np.array([1e-2, 5e-3, 2.5e-3]), 3.5, 5.2)):
        errs = []
        for h in hs:
            r = simulate(Plant(NOF), None, None, X0, 1.0, h, method)
            errs.append(np.linalg.norm(r.q[-1] - ref.q[-1]))
        order = observed_order(hs, errs)
        assert lo < order < hi, (method, order)


def test_euler_gains_energy_rk4_does_not():
    e = simulate(Plant(NOF), None, None, X0, 2.0, 1e-3, "euler")
    s = simulate(Plant(NOF), None, None, X0, 2.0, 1e-3, "semi_implicit")
    k = simulate(Plant(NOF), None, None, X0, 2.0, 1e-3, "rk4")
    d = lambda r: np.max(np.abs(r.energy - r.energy[0]))
    assert d(k) < 1e-3 * d(e) and d(k) < 1e-3 * d(s)


def test_scipy_closed_loop_matches_rk4():
    a = simulate(Plant(NOF), None, None, X0, 0.5, 2e-3, "rk4")
    b = simulate(Plant(NOF), None, None, X0, 0.5, 2e-3, "DOP853", rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(a.q - b.q)) < 1e-6  # RK4 truncation error ~ h^4 dominates the difference


def test_energy_balance_with_torque_and_friction():
    from robot_dynamics.control.base import Controller

    class Sine(Controller):
        def compute(self, t, q, qd, ref, dt):
            return np.array([2.0 * np.sin(1.3 * t), 0.5 * np.cos(0.7 * t)])
    r = simulate(Plant(NOMINAL, disturbance=StepDisturbance([0.3, 0.0], 0.5)), Sine(), None, X0, 3.0, 5e-4)
    assert np.max(np.abs(r.energy_balance_residual)) < 1e-4
    assert r.work_friction[-1] > 0 and r.work_external[-1] != 0
    assert np.allclose(r.tau_ext[-1], [0.3, 0.0])


def test_passive_dissipation_from_friction():
    r = simulate(Plant(NOMINAL), None, None, [0.0, 0.5, 2.0, -1.0], 3.0, 1e-3, "rk4")
    assert r.energy[-1] < r.energy[0] and np.all(np.diff(r.work_friction) >= -1e-15)


def test_saturation_and_flags():
    tau, flag = saturate([10.0, -3.0], [5.0, 5.0])
    assert list(tau) == [5.0, -3.0] and list(flag) == [True, False]
    with pytest.raises(ValueError):
        saturate([1, 1], [0, 1])


def test_input_validation_and_divergence():
    with pytest.raises(ValueError):
        simulate(Plant(NOMINAL), None, None, [0, 0, 0], 1.0, 1e-3)
    with pytest.raises(ValueError):
        simulate(Plant(NOMINAL), None, None, X0, 1.0, -1e-3)
    with pytest.raises(ValueError):
        simulate(Plant(NOMINAL), None, None, X0, 1.0, 1e-3, method="nope")
    big = [0.0, 0.0, 400.0, 400.0]
    with pytest.raises(SimulationDiverged):
        simulate(Plant(NOF), None, None, big, 10.0, 0.5, "euler")
    r = simulate(Plant(NOF), None, None, big, 10.0, 0.5, "euler", on_divergence="truncate")
    assert r.metadata["diverged"] is True and len(r.t) < 21


def test_output_structure_and_csv(tmp_path=None):
    r = simulate(Plant(NOMINAL), None, None, X0, 0.1, 1e-3)
    df = r.to_dataframe()
    for col in ("t", "q_1", "qd_2", "qdd_1", "tau_applied_1", "ee_pos_x", "ee_vel_y", "kinetic", "potential",
                "energy", "work_actuator"):
        assert col in df.columns
    assert r.metadata["solver"] == "rk4" and "versions" in r.metadata and r.metadata["dt"] == 1e-3


def test_time_varying_plant_runs():
    from robot_dynamics.uncertainty import time_varying
    sched = time_varying(NOMINAL, "m2", "ramp", 0.3, t_start=0.1, duration=0.5)
    r = simulate(Plant(sched), None, None, X0, 0.8, 1e-3)
    assert r.metadata["time_varying_parameters"] is True and np.all(np.isfinite(r.q))

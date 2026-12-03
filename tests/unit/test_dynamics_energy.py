import numpy as np
from scipy.integrate import solve_ivp
from robot_dynamics import ManipulatorParameters
from robot_dynamics.dynamics import (mass_matrix, coriolis_matrix, coriolis_vector,
                                     gravity_vector, friction_vector, forward_dynamics,
                                     inverse_dynamics, mechanical_energy, potential_energy,
                                     kinetic_energy)

P = ManipulatorParameters(l1=1.0, l2=0.9, m1=1.5, m2=0.8, c1=0.5, c2=0.4, I1=0.1, I2=0.04)


def _rand(n=50, seed=3):
    rng = np.random.default_rng(seed)
    return [(rng.uniform(-3, 3, 2), rng.uniform(-3, 3, 2)) for _ in range(n)]


def test_mass_matrix_symmetric_positive_definite():
    for q, _ in _rand():
        M = mass_matrix(q, P)
        assert np.allclose(M, M.T)
        assert np.all(np.linalg.eigvalsh(M) > 0)


def test_coriolis_matrix_and_vector_agree():
    for q, qd in _rand():
        np.testing.assert_allclose(coriolis_matrix(q, qd, P) @ qd, coriolis_vector(q, qd, P), atol=1e-13)


def test_mdot_minus_2c_skew_symmetric():
    h = 1e-6
    for q, qd in _rand():
        Mdot = (mass_matrix(q + h * qd, P) - mass_matrix(q - h * qd, P)) / (2 * h)
        N = Mdot - 2 * coriolis_matrix(q, qd, P)
        np.testing.assert_allclose(N, -N.T, atol=1e-7)


def test_gravity_is_gradient_of_potential():
    h = 1e-6
    for q, _ in _rand():
        g_num = np.array([(potential_energy(q + h * e, P) - potential_energy(q - h * e, P)) / (2 * h)
                          for e in np.eye(2)])
        np.testing.assert_allclose(gravity_vector(q, P), g_num, atol=1e-7)


def test_kinetic_energy_positive():
    for q, qd in _rand():
        assert kinetic_energy(q, qd, P) > 0


def test_inverse_forward_dynamics_roundtrip():
    for q, qd in _rand():
        qdd = np.array([0.7, -1.1])
        tau = inverse_dynamics(q, qd, qdd, P)
        np.testing.assert_allclose(forward_dynamics(q, qd, tau, P), qdd, atol=1e-10)


def test_friction_dissipative_including_regularized_coulomb():
    for _, qd in _rand():
        f = friction_vector(qd, P, coulomb=np.array([0.3, 0.2]), eps=1e-2)
        assert f @ qd >= 0
    assert np.allclose(friction_vector([0, 0], P, coulomb=np.array([0.3, 0.2])), 0)


def _rhs(P_, tau=lambda t, x: np.zeros(2)):
    def f(t, x):
        return np.concatenate([x[2:], forward_dynamics(x[:2], x[2:], tau(t, x), P_)])
    return f


def test_energy_conserved_frictionless_unforced():
    Pf = P.with_changes(b1=0.0, b2=0.0)
    x0 = np.array([0.5, 1.0, 1.0, -2.0])
    sol = solve_ivp(_rhs(Pf), (0, 10), x0, method="DOP853", rtol=1e-12, atol=1e-12, dense_output=False,
                    t_eval=np.linspace(0, 10, 500))
    E = np.array([mechanical_energy(x[:2], x[2:], Pf) for x in sol.y.T])
    assert np.max(np.abs(E - E[0])) / abs(E[0] if E[0] else 1) < 1e-9  # numerical, not exact


def test_energy_balance_with_friction_and_actuator():
    """dE = int tau.qd dt - int F.qd dt, with a smooth applied torque."""
    tau = lambda t, x: np.array([2.0 * np.sin(1.3 * t), 0.5 * np.cos(0.7 * t)])
    x0 = np.array([0.2, 0.4, 0.0, 0.0])

    def aug(t, y):
        x = y[:4]
        u = tau(t, x)
        dx = _rhs(P, tau)(t, x)
        F = friction_vector(x[2:], P)
        return np.concatenate([dx, [u @ x[2:], F @ x[2:]]])
    sol = solve_ivp(aug, (0, 8), np.concatenate([x0, [0, 0]]), method="DOP853", rtol=1e-11, atol=1e-11)
    y = sol.y[:, -1]
    dE = mechanical_energy(y[:2], y[2:4], P) - mechanical_energy(x0[:2], x0[2:], P)
    assert abs(dE - (y[4] - y[5])) < 1e-7
    assert y[5] > 0  # friction dissipated energy

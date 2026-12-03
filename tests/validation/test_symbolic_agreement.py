"""Numerical code vs independent SymPy derivation (T, V -> Euler-Lagrange)."""
import numpy as np
from robot_dynamics import ManipulatorParameters
from robot_dynamics.dynamics import (mass_matrix, coriolis_vector, gravity_vector,
                                     kinetic_energy, potential_energy)
from robot_dynamics.dynamics.lagrangian import derive

P = ManipulatorParameters(l1=1.2, l2=0.8, m1=2.0, m2=1.3, c1=0.55, c2=0.4,
                          I1=0.15, I2=0.05)
R = derive()
S = R["syms"]


def _sub(q, qd):
    return {S["l1"]: P.l1, S["m1"]: P.m1, S["m2"]: P.m2, S["c1"]: P.c1, S["c2"]: P.c2,
            S["I1"]: P.I1, S["I2"]: P.I2, S["g"]: P.g,
            S["Q1"]: q[0], S["Q2"]: q[1], S["V1"]: qd[0], S["V2"]: qd[1]}


def _cases():
    rng = np.random.default_rng(0)
    return [(rng.uniform(-3, 3, 2), rng.uniform(-4, 4, 2)) for _ in range(20)]


def test_mass_matrix_matches_symbolic():
    for q, qd in _cases():
        ref = np.array(R["M"].subs(_sub(q, qd)).evalf(), dtype=float)
        np.testing.assert_allclose(mass_matrix(q, P), ref, rtol=1e-12, atol=1e-12)


def test_coriolis_matches_symbolic():
    for q, qd in _cases():
        ref = np.array(R["Cqd"].subs(_sub(q, qd)).evalf(), dtype=float).ravel()
        np.testing.assert_allclose(coriolis_vector(q, qd, P), ref, rtol=1e-12, atol=1e-12)


def test_gravity_matches_symbolic_gradient_of_V():
    for q, qd in _cases():
        ref = np.array(R["G"].subs(_sub(q, qd)).evalf(), dtype=float).ravel()
        np.testing.assert_allclose(gravity_vector(q, P), ref, rtol=1e-12, atol=1e-12)


def test_energies_match_symbolic():
    for q, qd in _cases():
        T = float(R["T"].subs(_sub(q, qd)).evalf())
        V = float(R["V"].subs(_sub(q, qd)).evalf())
        assert abs(kinetic_energy(q, qd, P) - T) < 1e-10
        assert abs(potential_energy(q, P) - V) < 1e-10

"""Seeded randomized invariants (run without Hypothesis)."""
import numpy as np
from robot_dynamics import ManipulatorParameters
from robot_dynamics.dynamics import mass_matrix, forward_dynamics, inverse_dynamics


def test_random_valid_parameters_give_spd_mass_and_dynamics_roundtrip():
    rng = np.random.default_rng(11)
    for _ in range(300):
        l = rng.uniform(0.1, 3, 2); m = rng.uniform(0.1, 5, 2); c = rng.uniform(0.05, 0.95, 2) * l
        I = rng.uniform(0.01, 1.0, 2) * m * c * (l - c)
        p = ManipulatorParameters(l1=l[0], l2=l[1], m1=m[0], m2=m[1], c1=c[0], c2=c[1], I1=I[0], I2=I[1])
        q, qd, qdd = rng.uniform(-6, 6, 2), rng.uniform(-5, 5, 2), rng.uniform(-5, 5, 2)
        assert np.all(np.linalg.eigvalsh(mass_matrix(q, p)) > 0)
        np.testing.assert_allclose(forward_dynamics(q, qd, inverse_dynamics(q, qd, qdd, p), p), qdd, atol=1e-6, rtol=1e-6)

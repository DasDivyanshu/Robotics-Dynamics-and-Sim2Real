"""Property-based tests (Hypothesis). Skipped automatically if Hypothesis is not installed."""
import numpy as np
import pytest
hyp = pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st
from robot_dynamics import ManipulatorParameters
from robot_dynamics.dynamics import mass_matrix, forward_dynamics, inverse_dynamics
from robot_dynamics.kinematics import forward_kinematics, inverse_kinematics

ang = st.floats(-6.0, 6.0)
pos = st.floats(0.05, 5.0)


@st.composite
def valid_params(draw):
    l = draw(pos); m = draw(pos); frac = draw(st.floats(0.05, 0.95)); c = frac * l
    I = draw(st.floats(0.01, 1.0)) * m * c * (l - c)
    return ManipulatorParameters(l1=l, l2=l, m1=m, m2=m, c1=c, c2=c, I1=I, I2=I)


@settings(max_examples=100, deadline=None)
@given(valid_params(), ang, ang)
def test_mass_matrix_spd(p, q1, q2):
    M = mass_matrix([q1, q2], p)
    assert np.allclose(M, M.T) and np.all(np.linalg.eigvalsh(M) > 0)


@settings(max_examples=100, deadline=None)
@given(valid_params(), ang, ang, st.floats(-5, 5), st.floats(-5, 5), st.floats(-5, 5), st.floats(-5, 5))
def test_dynamics_roundtrip(p, q1, q2, w1, w2, a1, a2):
    tau = inverse_dynamics([q1, q2], [w1, w2], [a1, a2], p)
    assert np.allclose(forward_dynamics([q1, q2], [w1, w2], tau, p), [a1, a2], atol=1e-6, rtol=1e-6)


@settings(max_examples=100, deadline=None)
@given(st.floats(0.2, 2.0), st.floats(0.2, 2.0), st.floats(0.01, 0.99), st.floats(-3.1, 3.1), st.sampled_from(["up", "down"]))
def test_ik_fk_roundtrip(l1, l2, frac, th, elbow):
    r = abs(l1 - l2) + frac * (l1 + l2 - abs(l1 - l2))
    x, y = r * np.cos(th), r * np.sin(th)
    q = inverse_kinematics(x, y, l1, l2, elbow)
    assert np.allclose(forward_kinematics(q, l1, l2)[:2], [x, y], atol=1e-9)

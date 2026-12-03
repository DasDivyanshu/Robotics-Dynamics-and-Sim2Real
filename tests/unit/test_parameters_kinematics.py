import numpy as np
import pytest
from robot_dynamics import ManipulatorParameters, ParameterError
from robot_dynamics.kinematics import (forward_kinematics, inverse_kinematics, jacobian,
                                       ReachabilityError, SingularityError,
                                       manipulability, is_singular)


def test_default_parameters_valid():
    ManipulatorParameters()


@pytest.mark.parametrize("kw", [dict(m1=-1.0), dict(l2=0.0), dict(I1=0.0), dict(b1=-0.1),
                                dict(c1=1.5), dict(c2=0.0), dict(g=float("nan")),
                                dict(m1=float("inf")), dict(g=0.0),
                                dict(I1=10.0)])  # violates axial bound
def test_invalid_parameters_rejected(kw):
    with pytest.raises(ParameterError):
        ManipulatorParameters(**kw)


def test_forward_kinematics_known_poses():
    np.testing.assert_allclose(forward_kinematics([0, 0], 1, 1)[:2], [2, 0], atol=1e-15)
    np.testing.assert_allclose(forward_kinematics([np.pi / 2, 0], 1, 1)[:2], [0, 2], atol=1e-15)
    np.testing.assert_allclose(forward_kinematics([0, np.pi / 2], 1, 1)[:2], [1, 1], atol=1e-15)
    assert forward_kinematics([0.3, 0.4], 1, 1)[2] == pytest.approx(0.7)


@pytest.mark.parametrize("elbow", ["up", "down"])
def test_fk_ik_roundtrip(elbow):
    rng = np.random.default_rng(1)
    l1, l2 = 1.0, 0.7
    for _ in range(200):
        r = rng.uniform(abs(l1 - l2) + 0.01, l1 + l2 - 0.01)
        th = rng.uniform(-np.pi, np.pi)
        x, y = r * np.cos(th), r * np.sin(th)
        q = inverse_kinematics(x, y, l1, l2, elbow)
        np.testing.assert_allclose(forward_kinematics(q, l1, l2)[:2], [x, y], atol=1e-12)
        assert (q[1] < 0) == (elbow == "up")


def test_ik_unreachable_and_singular():
    with pytest.raises(ReachabilityError):
        inverse_kinematics(2.5, 0, 1, 1)
    with pytest.raises(ReachabilityError):
        inverse_kinematics(0.1, 0, 1, 0.5)  # inside inner hole
    with pytest.raises(SingularityError):
        inverse_kinematics(0, 0, 1, 1)
    q = inverse_kinematics(2.0, 0, 1, 1)  # fully stretched: both branches coincide
    np.testing.assert_allclose(q, [0, 0], atol=1e-7)


def test_jacobian_matches_finite_difference():
    rng = np.random.default_rng(2)
    l1, l2, h = 1.1, 0.6, 1e-6
    for _ in range(50):
        q = rng.uniform(-3, 3, 2)
        J = jacobian(q, l1, l2)
        Jn = np.empty((2, 2))
        for k in range(2):
            d = np.zeros(2); d[k] = h
            Jn[:, k] = (forward_kinematics(q + d, l1, l2)[:2]
                        - forward_kinematics(q - d, l1, l2)[:2]) / (2 * h)
        np.testing.assert_allclose(J, Jn, atol=1e-8)


def test_singularities_det_is_l1l2_sin_q2():
    q = np.array([0.4, 0.9])
    assert manipulability(q, 1.0, 0.7) == pytest.approx(0.7 * abs(np.sin(0.9)))
    assert is_singular([0.4, 0.0], 1, 1) and is_singular([0.4, np.pi], 1, 1)
    assert not is_singular([0.4, 1.0], 1, 1)

import numpy as np
import pytest
from helpers import NOMINAL
from robot_dynamics import ParameterError
from robot_dynamics.uncertainty import (apply_relative, BoundedUncertainty, RandomUncertainty,
                                        sample_parameters, local_sensitivity, rank_sensitivity,
                                        UNCERTAIN_PARAMETERS, time_varying)
from robot_dynamics.analysis.statistics import summarize, bootstrap_ci

SPREAD = {k: 0.1 for k in UNCERTAIN_PARAMETERS}


def test_apply_relative_and_coupling_and_validation():
    p = apply_relative(NOMINAL, {"m1": 0.1})
    assert p.m1 == pytest.approx(1.65) and p.I1 == NOMINAL.I1
    pc = apply_relative(NOMINAL, {"m1": 0.1}, couple_inertia=True)
    assert pc.I1 == pytest.approx(NOMINAL.I1 * 1.1)
    with pytest.raises(ParameterError):
        apply_relative(NOMINAL, {"m1": -1.5})
    with pytest.raises(KeyError):
        apply_relative(NOMINAL, {"l1": 0.1})


def test_bounded_uncertainty_within_bounds_and_corners():
    bu = BoundedUncertainty({"m1": (-0.2, 0.1), "b1": (-0.5, 0.5)})
    rng = np.random.default_rng(0)
    for _ in range(100):
        _, d = bu.sample(NOMINAL, rng)
        assert -0.2 <= d["m1"] <= 0.1 and -0.5 <= d["b1"] <= 0.5
    assert len(bu.corners(NOMINAL)) == 4


def test_random_sampling_reproducible_valid_truncated():
    a = sample_parameters(NOMINAL, RandomUncertainty(SPREAD), 200, seed=7)
    b = sample_parameters(NOMINAL, RandomUncertainty(SPREAD), 200, seed=7)
    c = sample_parameters(NOMINAL, RandomUncertainty(SPREAD), 200, seed=8)
    assert np.array_equal(a[1], b[1]) and not np.array_equal(a[1], c[1])
    assert np.max(np.abs(a[1])) <= 0.2 + 1e-12  # truncated at 2 sigma
    assert all(isinstance(p.m1, float) and p.m1 > 0 for p in a[0])


def test_correlated_sampling_has_requested_correlation():
    names = list(SPREAD); R = np.eye(len(names)); R[0, 4] = R[4, 0] = 0.8
    for dist in ("normal", "uniform"):
        _, d, _ = sample_parameters(NOMINAL, RandomUncertainty(SPREAD, dist, correlation=R), 4000, seed=1)
        assert abs(np.corrcoef(d[:, 0], d[:, 4])[0, 1] - 0.8) < 0.05
        assert abs(np.corrcoef(d[:, 0], d[:, 1])[0, 1]) < 0.08
    with pytest.raises(ValueError):
        RandomUncertainty(SPREAD, correlation=np.ones((8, 8)))  # singular


def test_rejection_of_invalid_samples_is_reported():
    # nominal I is 1/3 of the axial bound, so relative deviations > +2 (or < -1) are invalid
    spec = RandomUncertainty({"I1": 2.5, "I2": 2.5}, "uniform")
    p, d, info = sample_parameters(NOMINAL, spec, 100, seed=3)
    assert info["rejected"] > 0 and len(p) == 100


def test_local_and_rank_sensitivity_on_known_function():
    f = lambda p: 3.0 * abs(p.m1 / NOMINAL.m1 - 1) + 0.5 * abs(p.b1 / NOMINAL.b1 - 1)
    s = local_sensitivity(f, NOMINAL, ["m1", "b1", "m2"], rel_step=0.1)
    assert s["m1"]["mean_abs_slope"] == pytest.approx(3.0) and s["b1"]["mean_abs_slope"] == pytest.approx(0.5)
    assert s["m2"]["mean_abs_slope"] == pytest.approx(0.0)
    rng = np.random.default_rng(0); d = rng.uniform(-1, 1, (500, 2)); y = 2 * d[:, 0] + 0.01 * d[:, 1]
    r = rank_sensitivity(["a", "b"], d, y)
    assert r["a"]["spearman_signed"] > 0.95 and abs(r["b"]["spearman_signed"]) < 0.2


def test_time_varying_schedules():
    s = time_varying(NOMINAL, "m2", "step", 0.2, t_start=1.0)
    assert s(0.5).m2 == NOMINAL.m2 and s(1.5).m2 == pytest.approx(1.2 * NOMINAL.m2)
    r = time_varying(NOMINAL, "b1", "ramp", 1.0, t_start=0.0, duration=2.0)
    assert r(1.0).b1 == pytest.approx(1.5 * NOMINAL.b1) and r(5.0).b1 == pytest.approx(2 * NOMINAL.b1)
    w = time_varying(NOMINAL, "m1", "sinusoid", 0.1, freq_hz=1.0)
    assert w(0.25).m1 == pytest.approx(1.1 * NOMINAL.m1)


def test_statistics_summary():
    x = np.arange(1.0, 101.0)
    s = summarize(x)
    assert s["n"] == 100 and s["mean"] == 50.5 and s["median"] == 50.5 and s["min_observed"] == 1
    assert s["mean_ci_low"] < 50.5 < s["mean_ci_high"]
    lo, hi = bootstrap_ci(x, seed=0); assert lo < 50.5 < hi
    assert summarize([np.nan])["n"] == 0

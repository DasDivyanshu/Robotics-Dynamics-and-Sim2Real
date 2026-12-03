"""Executes notebook code cells headlessly and calls the interactive functions with NON-default inputs.

Limitation: the ipywidgets UI itself is not exercised (widgets absent in CI); `interactive()` falls back to a
single call with default values. Invalid inputs must print a message instead of raising.
"""
import contextlib
import io
import json
import os
import pathlib

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
NBDIR = ROOT / "interactive"


def _load(name):
    nb = json.loads((NBDIR / f"{name}.ipynb").read_text())
    ns = {"__name__": "__main__"}
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src = "\n".join(l for l in "".join(cell["source"]).splitlines() if not l.lstrip().startswith("%"))
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(src, name, "exec"), ns)
    plt.close("all")
    return ns


def _call(ns, fn, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ns[fn](**kw)
    plt.close("all")
    return buf.getvalue()


def test_all_notebooks_are_valid_json_with_expected_structure():
    files = sorted(NBDIR.glob("*.ipynb"))
    assert len(files) == 9
    for f in files:
        nb = json.loads(f.read_text())
        assert nb["nbformat"] == 4 and nb["cells"][0]["cell_type"] == "markdown"
        text = "".join("".join(c["source"]) for c in nb["cells"])
        assert "Limitation" in text or "limitation" in text.lower()


def test_nb01_explorer_valid_extreme_and_invalid_inputs():
    ns = _load("01_manipulator_explorer")
    out = _call(ns, "explore", l1=1.0, l2=0.2, m1=5.0, m2=0.2, c1_frac=0.3, c2_frac=0.7, inertia_scale=0.5, b=0.0, g=1.6,
                q1_deg=-120, q2_deg=100, w1=3.0, w2=-2.0, duration=1.0, animate=False)
    assert "final energy change" in out
    bad = _call(ns, "explore", l1=0.5, l2=0.4, m1=1.5, m2=1.0, c1_frac=0.1, c2_frac=0.5, inertia_scale=3.0, b=0.2, g=9.81,
                q1_deg=0, q2_deg=0, w1=0, w2=0, duration=1.0, animate=False)
    assert "Invalid physical parameters" in bad


def test_nb02_kinematics_unreachable_and_singular_inputs():
    ns = _load("02_kinematics_explorer")
    out = _call(ns, "kin", l1=0.5, l2=0.4, q1_deg=0, q2_deg=0, qd1=1, qd2=1, tx=1.0, ty=1.0, elbow="down")
    assert "outside the workspace" in out and "singular: True" in out
    ok = _call(ns, "kin", l1=0.5, l2=0.5, q1_deg=10, q2_deg=-100, qd1=0, qd2=0, tx=0.5, ty=0.5, elbow="up")
    assert "IK solution" in ok


def test_nb03_nb04_dynamics_and_energy():
    out = _call(_load("03_dynamics_explorer"), "dyn", l1=0.6, l2=0.3, m1=2.0, m2=0.5, c1_frac=0.4, c2_frac=0.6, inertia_scale=1.0, b=0.1, g=9.81,
                q1_deg=45, q2_deg=-30, w1=1, w2=1, tau1=3, tau2=-1, coulomb=0.3)
    assert "positive definite: True" in out
    ns = _load("04_energy_explorer")
    out = _call(ns, "energy", b=0.0, tau_amp=0.0, tau_freq=1.0, q1_deg=30, q2_deg=60, duration=2.0, method="euler")
    assert "max |balance residual|" in out


def test_nb05_numerical_lab_other_settings():
    out = _call(_load("05_numerical_methods"), "lab", duration=1.0, log10_dt=-2.5, log10_rtol=-6)
    assert "rk4" in out and "DOP853" in out


def test_nb06_nb07_uncertainty_and_controllers():
    ns = _load("06_model_uncertainty")
    bad = _call(ns, "unc", d_mass=-100, d_inertia=0, d_com=0, d_friction=0, controller="pid", reference="sine", duration=1.0)
    assert "Invalid physical parameters" in bad
    ok = _call(ns, "unc", d_mass=30, d_inertia=100, d_com=10, d_friction=200, controller="pid", reference="cartesian", duration=2.0)
    assert "RMSE" in ok
    out = _call(_load("07_controller_laboratory"), "lab", mismatch_pct=-30, tau_limit=12.0, gain_scale=0.5, reference="p2p_fast", duration=2.0)
    assert "computed_torque" in out


def test_nb08_nb09_adaptive_and_monte_carlo():
    ns = _load("08_adaptive_control")
    out = _call(ns, "adapt", mismatch_pct=-30, gamma_scale=0.0, reference="hold", duration=3.0)
    assert "small tracking error does not imply" in out
    out = _call(ns, "adapt", mismatch_pct=50, gamma_scale=2.0, reference="multisine", duration=4.0)
    assert "final relative parameter errors" in out
    out = _call(_load("09_monte_carlo"), "mc", n_trials=5, seed=3, sd_mass=5, sd_inertia=10, sd_com=2, sd_friction=20,
                distribution="uniform", controller="pid", metric="peak_tau", duration=1.0)
    assert "rejected" in out

import json
import pathlib
import numpy as np
import pandas as pd
import pytest
import yaml

from robot_dynamics.experiments.__main__ import main
from robot_dynamics.experiments.runner import REGISTRY, PLANNED, REPO_ROOT, load_config, run_experiment

REQUIRED = ("id", "title", "status", "research_question", "objective", "hypothesis", "independent_variables",
            "dependent_variables", "controlled_variables", "methodology", "limitations", "profiles")


def test_every_experiment_has_complete_config_and_both_profiles():
    for eid in list(REGISTRY) + list(PLANNED):
        cfg = load_config(eid)
        assert cfg["id"] == eid and all(k in cfg for k in REQUIRED), eid
        if eid in REGISTRY:
            assert {"quick", "full"} <= set(cfg["profiles"]) and cfg["status"] == "implemented"
        assert "planned" in cfg["status"] or cfg["status"] == "implemented"


def test_interpretations_only_for_implemented_experiments():
    interp = yaml.safe_load((REPO_ROOT / "experiments" / "interpretations.yaml").read_text())
    assert set(interp) <= set(REGISTRY) and "E17" not in interp


def test_cli_list_planned_and_errors(capsys=None):
    assert main(["list"]) == 0
    assert main(["run", "--experiment", "E17"]) == 2        # planned: refused, not faked
    assert main(["run", "--experiment", "E99"]) == 2        # unknown
    assert main(["run", "--experiment", "E06", "--config", "/nonexistent.yaml"]) == 2


def _tiny_config(tmp):
    cfg = load_config("E06")
    cfg["profiles"]["quick"] = dict(duration=1.0, levels=[-0.2, 0.0, 0.2])
    p = pathlib.Path(tmp) / "cfg.yaml"; p.write_text(yaml.safe_dump(cfg)); return p


def test_cli_run_is_reproducible_and_writes_outputs(tmp_path=None):
    import tempfile
    tmp = pathlib.Path(tempfile.mkdtemp()); cfg = _tiny_config(tmp)
    outs = []
    for k in range(2):
        out = tmp / f"run{k}"
        assert main(["run", "-e", "E06", "--profile", "quick", "--out", str(out), "--config", str(cfg), "--quiet", "--seed", "5"]) == 0
        outs.append(out)
    a = (outs[0] / "datasets" / "E06_mismatch_sweep.csv").read_bytes()
    b = (outs[1] / "datasets" / "E06_mismatch_sweep.csv").read_bytes()
    assert a == b                                              # deterministic
    assert (outs[0] / "figures" / "E06_degradation.png").exists()
    meta = json.loads((outs[0] / "summaries" / "E06_metadata.json").read_text())
    assert meta["seed"] == 5 and "versions" in meta and meta["profile"] == "quick"
    df = pd.read_csv(outs[0] / "datasets" / "E06_mismatch_sweep.csv")
    assert set(df.controller) == {"pid", "computed_torque"} and len(df) == 6


def test_monte_carlo_reproducible_with_seed_and_changes_with_seed():
    import tempfile
    tmp = pathlib.Path(tempfile.mkdtemp())
    cfg = load_config("E14"); cfg["profiles"]["quick"] = dict(duration=0.8, n_samples=3)
    p = tmp / "c.yaml"; p.write_text(yaml.safe_dump(cfg))
    res = {}
    for seed in (1, 1, 2):
        out = tmp / f"s{seed}_{len(res)}"
        run_experiment("E14", "quick", out, seed, p, progress=False, readme=False)
        res[out.name] = pd.read_csv(out / "datasets" / "E14_samples.csv").rmse.values
    v = list(res.values())
    assert np.array_equal(v[0], v[1]) and not np.array_equal(v[0], v[2])


def test_scientific_regression_of_committed_quick_results():
    """Guards the headline qualitative findings against silent breakage (loose tolerances on purpose)."""
    d = REPO_ROOT / "results" / "datasets"
    if not (d / "E06_mismatch_sweep.csv").exists():
        pytest.skip("results not generated")
    m = pd.read_csv(d / "E01_matched_metrics.csv").set_index("controller").rmse
    assert m["computed_torque"] < 5e-4 and m["adaptive"] < 5e-4 and m["pid"] > 10 * m["computed_torque"]
    conv = json.loads((REPO_ROOT / "results" / "summaries" / "E09_summary.json").read_text())["summary"]["observed_order_last_three_dts"]
    assert 3.5 < conv["rk4"] < 5.0 and 0.7 < conv["euler"] < 1.4 and 0.7 < conv["semi_implicit"] < 1.4
    e7 = pd.read_csv(d / "E07_adaptive_comparison.csv")
    off = e7[e7.mismatch.abs() >= 0.2].pivot_table(index="mismatch", columns="controller", values="rmse_late_half")
    assert (off.adaptive < 0.2 * off.adaptive_frozen).all()

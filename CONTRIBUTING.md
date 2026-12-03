# Contributing
**Setup:** `pip install -e ".[dev]"`. **Tests:** `pytest` must pass; add tests with every change (unit tests for code, validation tests for mathematics, integration tests for experiments/notebooks).
**Standards:** type hints and docstrings on public APIs; SI units and radians; validate inputs explicitly; no hidden global state; random code takes a seed; do not duplicate mathematical expressions (reuse `dynamics/`); `ruff check src tests scripts` should be clean.
**Mathematics:** any change to equations needs an independent check (SymPy or a numerical identity) in `tests/validation`. Do not loosen a tolerance to make a test pass - find and fix the cause, or justify the numerical reasoning in the commit.
**Experiments:** add `experiments/<ID>_*/config.yaml` (hypothesis, variables, methodology, limitations, quick and full profiles) via `scripts/generate_experiment_configs.py`, implement the function in `src/robot_dynamics/experiments/`, register it in `runner.py`, run it, and write an interpretation based on the actual output. Never present planned work as completed, and report negative results.
**Docs:** update `docs/` and the status table in the README with every user-visible change.
**Process:** fork, branch, open a pull request describing the change and its verification.

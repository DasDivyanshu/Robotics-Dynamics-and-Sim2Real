# Reproducibility

- Deterministic code: no hidden global state; random draws use `numpy.random.default_rng(seed)`; the CLI records seed, solver settings, profile, config and package versions in `results/summaries/<ID>_metadata.json`.
- Same configuration + seed + library versions -> identical CSVs (tested by running E06 twice and E14 with equal seeds). Across different NumPy/SciPy/BLAS versions or CPUs, small floating-point differences are possible; expect agreement to numerical tolerance, not bitwise.
- **Not deterministic by nature:** wall-time columns in E09 and `runtime_seconds` in metadata.
- Regenerate everything: `python -m robot_dynamics.experiments run --all --profile quick` (about 4.5 minutes on one CPU core in the development environment). The `full` profile takes much longer and has not been timed.
- Committed outputs are quick-profile, seed 0. The CLI expects a repository checkout (configs live in `experiments/`); use `--config` otherwise.
- Notebooks: `python scripts/build_notebooks.py` regenerates sources; `python scripts/run_notebooks.py --write` executes with default controls and embeds outputs.

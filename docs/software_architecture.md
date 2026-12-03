# Software architecture

```
src/robot_dynamics/
  parameters.py            ManipulatorParameters + validation
  state.py                 SimulationResult (documented output schema)
  trajectories.py          sinusoid, multisine, quintic p2p, Cartesian line (analytic derivatives)
  kinematics/              forward, inverse, jacobian (+ jacobian_dot)
  dynamics/                mass_matrix, coriolis, gravity, friction, energy, equations; lagrangian (SymPy verification only)
  simulation/              engine (Plant, simulate, simulate_free_scipy), integrators, actuators, disturbances
  control/                 base, pid, computed_torque, adaptive/{regressor, slotine_li}
  uncertainty/             models (deterministic, bounded, time-varying), sampling (random, correlated), sensitivity, propagation
  analysis/                metrics, statistics, convergence, energy_analysis
  experiments/             defaults, common, e_*.py (experiment code), runner, __main__ (CLI)
  visualization/           plots (matplotlib, animation), widgets (ipywidgets wrapper)
experiments/<ID>_*/        config.yaml + generated README for each experiment (E17 planned)
interactive/               nine notebooks     results/  figures, datasets, summaries     tests/  unit, integration, properties, validation
```
**Dependency direction:** `parameters` <- `kinematics`, `dynamics` <- `simulation` <- `control`/`uncertainty`/`analysis` <- `experiments` <- CLI; `visualization` depends on results only. No circular imports.
**Separation of concerns:** physical parameters vs numerical settings; plant dynamics vs controllers (controllers see only measured `q, qd` and the reference); simulation vs visualisation; experiment configuration (YAML) vs execution (Python).
Mathematical expressions are implemented once (`dynamics/`), and `control/adaptive/regressor.py` is tested against them rather than duplicating them silently. SymPy is only needed for verification (`lagrangian.py`).

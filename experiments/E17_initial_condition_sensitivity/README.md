# E17 - Initial-condition sensitivity

**Status:** planned (not implemented)  |  **Research question:** RQ4 (candidate)

## Objective
Planned: sensitivity of free-motion response to initial joint configurations and velocities.
## Hypothesis
Not yet formulated.
## Independent variables
- initial joint angles/velocities
## Dependent variables
- response divergence measures
## Controlled variables
- Nominal robot (src/robot_dynamics/experiments/defaults.py)
- Controller gains (fixed, not retuned)
- Initial state = reference state at t=0
- Torque limit 40 N m per joint (unless stated)
- Solver and time step
## Mathematical methodology
Not implemented.
## Reproduce
```bash
python -m robot_dynamics.experiments run --experiment E17 --profile quick
```
Configuration: [`config.yaml`](config.yaml). Raw/processed data: `results/datasets/E17_*.csv`; figures: `results/figures/E17_*.png`; summary: `results/summaries/E17_summary.json`.

## Results
None. This experiment is planned and has not been implemented or run.
## Limitations
- Both models are simulations: results do not establish behaviour of a physical robot.
- Planar rigid 2R arm, viscous friction (unless stated), no actuator dynamics, perfect state measurement, no noise.

# API reference (essentials; full docstrings are in the source)
```python
from robot_dynamics import ManipulatorParameters
from robot_dynamics.dynamics import mass_matrix, coriolis_matrix, gravity_vector, friction_vector, forward_dynamics, inverse_dynamics, mechanical_energy
from robot_dynamics.kinematics import forward_kinematics, inverse_kinematics, jacobian
from robot_dynamics.simulation import Plant, simulate, simulate_free_scipy, StepDisturbance
from robot_dynamics.control import PIDController, ComputedTorqueController, SlotineLiController, OpenLoopTorque
from robot_dynamics.trajectories import sinusoidal, multisine, quintic_point_to_point, cartesian_line
from robot_dynamics.analysis.metrics import all_metrics, settling_time, overshoot
from robot_dynamics.uncertainty import apply_relative, RandomUncertainty, sample_parameters, monte_carlo, local_sensitivity
```
- `simulate(plant, controller, reference, x0, duration, dt, method="rk4", ...) -> SimulationResult` (schema in `state.py`; `.to_dataframe()`, `.save_csv()`).
- `Plant(parameters | callable(t), tau_limit, coulomb, coulomb_eps, disturbance)`.
- Controllers implement `reset(t0, q0, qd0)`, `compute(t, q, qd, ref, dt) -> tau`, `state() -> dict`. `ref = (q_d, qd_d, qdd_d)`.
- CLI: `python -m robot_dynamics.experiments {list | run --experiment E02 | run --all} [--profile quick|full] [--out DIR] [--seed N] [--config FILE]`.

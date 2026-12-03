# Glossary
- **Nominal model** - parameters the controller assumes. **Reference plant** - parameters of the simulated system being controlled.
- **Sim-to-real gap (computational analogue)** - here, the mismatch between those two models.
- **M, C, G, F** - mass matrix, Coriolis/centrifugal matrix, gravity vector, friction vector.
- **Computed torque** - inverse-dynamics control using the nominal model. **Slotine-Li** - passivity-based adaptive manipulator control using the regressor.
- **Regressor Y** - matrix with `tau = Y theta`. **Base parameters** - minimal parameter combinations that appear in the dynamics.
- **Persistent excitation** - condition for parameter convergence in adaptive control. **Tracking convergence** - `e -> 0`; **parameter convergence** - `theta_hat -> theta`.
- **ZOH** - zero-order hold (torque constant over a control step). **RMSE** - root-mean-square error. **J_tau** - integral of squared torque (not energy).
- **Settling time** - first time after which the error remains inside a band until the end. **Anti-windup** - preventing integrator growth during saturation.

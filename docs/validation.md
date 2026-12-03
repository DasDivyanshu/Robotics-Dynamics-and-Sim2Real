# Validation

`pytest` (unit, integration, properties, validation). What each group establishes - and what it does not.

| Area | Checks | Establishes | Does not establish |
|---|---|---|---|
| Parameters | invalid/NaN/inf/negative/bound violations rejected | input hygiene | physical realism of chosen values |
| Kinematics | FK known poses, FK/IK round trip (both elbows), unreachable & singular IK, Jacobian vs finite difference, `det J` identity | code matches the geometry | - |
| Dynamics | `M` symmetric positive definite, `C qd` vs matrix form, `Mdot - 2C` skew, `G = dV/dq`, inverse/forward round trip, friction dissipation | internal consistency of the model | agreement with a physical arm |
| **Symbolic** | M, C qd, G, T, V equal an independent SymPy derivation at 20 random states (~1e-12) | the code implements the Lagrangian model; the spec's formulas are correct | correctness of the modelling assumptions |
| Energy | RK4 conservation (frictionless, unforced) to ~1e-9; energy balance with torque, friction, disturbance; dissipation | simulator bookkeeping | exact conservation (numerical only) |
| Numerical | observed orders (Euler 1, semi-implicit 1, RK4 ~4) vs a DOP853 reference; Euler gains energy, RK4 does not; SciPy vs RK4 agreement; determinism; divergence handling; bad inputs | integrators behave as theory predicts | accuracy beyond the numerical reference |
| Controllers | PID tracking/saturation/anti-windup; computed torque matched vs mismatched; regressor identity `Y theta`; adaptive beats frozen ablation; Lyapunov function non-increasing (discretisation tolerance); tracking-vs-parameter convergence | implementations behave consistent with theory | stability under saturation/noise |
| Uncertainty | bounds, truncation, reproducible seeds, requested correlation, rejection reporting, time-varying schedules, sensitivity on a known function, statistics | sampler correctness | that the chosen distributions are realistic |
| Integration | every config complete; CLI errors; two runs byte-identical; seed dependence; 9 notebooks executed with non-default and invalid inputs; qualitative regression of committed results | reproducibility, no silent breakage | widget UI behaviour (not exercised) |
| Properties | seeded randomised invariants (run); Hypothesis versions (skipped when Hypothesis is absent) | invariants over wide parameter ranges | - |

Passing tests show mathematical and numerical consistency with the stated model. They are **not** real-world validation. When a test failed during development its cause was identified first (for example, Euler step sizes too coarse to be asymptotic; an `ee_*` column-naming flaw, which was a code fix) and no tolerance was loosened merely to pass.

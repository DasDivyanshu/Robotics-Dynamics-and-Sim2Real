# Technical design (Stage 1)

## Specification audit
The reference expressions in the project specification (M, C, G, forward kinematics, energy)
were re-derived independently with SymPy from kinetic and potential energy
(`src/robot_dynamics/dynamics/lagrangian.py`). All agree; **no corrections were needed**.
Also verified: with the chosen C (Christoffel form), `Mdot - 2C` is skew-symmetric.

## Added decisions
* Elbow convention: q2 > 0 = elbow-down, q2 < 0 = elbow-up (y up, q2 relative).
* Parameter validation: 0 < c < l and 0 < I <= m c (l - c) (slender-link bound, can be disabled).
* Coulomb friction is optional and regularized with tanh (no stiction modelled).
* Potential energy has zero reference at base height.

## Failure modes to watch
Explicit Euler energy growth; stiffness from high-gain PID with derivative filter; IK at
workspace boundary and at q2 = 0, pi (Jacobian singular); adaptive-controller parameter drift
without persistent excitation.

## Implementation checklist (final state of this delivery)
See the status table in the top-level README for the authoritative list. Summary: Stages 1-9 implemented; experiments E01-E16 and E18 run (quick profile);
E17 planned; full profile, CI, ruff/mypy, Hypothesis tests and Colab not executed in the authoring environment.

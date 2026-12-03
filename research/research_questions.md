# Research questions

The study is a **computational analogue** of the sim-to-real gap: a nominal model (used by controllers) is compared with a
differently parameterised simulated plant. There is no physical robot.

| ID | Question | Experiments |
|---|---|---|
| RQ1 | How do variations in link mass, moment of inertia, centre-of-mass location and joint friction affect dynamic behaviour and trajectory-tracking accuracy of a two-link manipulator? | E01-E05, E08, E13, E14, E16 |
| RQ2 | How does model-based control performance deteriorate as the discrepancy between the nominal model and the simulated plant grows? | E06, E08, E11, E12, E14 |
| RQ3 | To what extent can adaptive control compensate for degradation caused by mismatched parameters? | E07, E11, E14, E15, E18 |
| RQ4 | How do integrators, tolerances, step size and model assumptions affect the accuracy and reliability of simulated dynamics? | E01, E09, E10 |

E17 (initial-condition sensitivity) is **planned**, not implemented. Hypotheses and outcomes: [hypotheses.md](hypotheses.md).

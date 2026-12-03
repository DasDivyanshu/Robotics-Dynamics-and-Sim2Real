# Hypotheses and outcomes (committed quick-profile run, seed 0)

Hypotheses were written in each `experiments/*/config.yaml` before the results were examined. "Outcome" is a plain reading of
the generated tables; detailed numbers are in each experiment README. Small samples and one robot/gain configuration limit generality.

| Exp | Hypothesis (short) | Outcome |
|---|---|---|
| E01 | Matched CT has a small sampled-data floor; RK4 conserves energy far better than Euler variants | Supported |
| E02 | CT error grows with mass error; m2 matters more than m1 | Growth supported; **m2 > m1 not supported** |
| E03 | COM error matters more than rotational inertia | Supported |
| E04 | Viscous mismatch matters less than mass; Coulomb gives persistent error | Per-percent yes (~4x), but not in absolute terms; Coulomb supported |
| E05 | Mass dominates; interactions small | Mass dominates; interaction (mass x friction) **not negligible** for CT. Design changed after first run (disclosed) |
| E06 | CT better when accurate, degrades faster than PID | Supported; crossover at about -13% / +18% for these gains |
| E07 | Adaptation reduces late error vs frozen ablation | Supported (~15x); parameters did **not** converge |
| E08 | Ranking depends on trajectory; error grows with reference acceleration | Supported for PID; weak for CT |
| E09 | Orders 1, 1, 4; adaptive solvers cheaper | Supported (observed 0.87, 1.15, 4.14) |
| E10 | Euler diverges at large dt; RK4 tolerates larger omega*dt | Part A supported; **RK4 claim contradicted** (see interpretation) |
| E11 | PID rejects step disturbances; CT keeps offset | Supported |
| E12 | Degradation below demanded torque; no-AW overshoots more | Supported (limits below ~10.2 N m are physically infeasible for the start pose) |
| E13 | Gravity/COM parameters outrank inertias | Supported (local); global estimate low-confidence |
| E14 | Right-skew; CT lowest median | **CT lowest median not supported**; skewness untested |
| E15 | Rich references identify all 7 parameters | Mostly supported; point-to-point leaves theta2 26% off |
| E16 | Joint-speed demand grows toward the boundary | Consistent; only finite values tested |
| E18 | Tracking converges, parameters need not | Supported (single run per reference, 15 s) |

# Limitations

- **No physical robot and no hardware validation.** The "reference plant" is another mathematical model; results show robustness to *model mismatch within simulation*, not transfer to hardware.
- Planar, rigid, two-link arm; viscous (and optional regularised Coulomb) friction; no stiction, backlash, flexibility, joint limits or gravity-model errors.
- Ideal torque actuators with saturation only; no motor electrical model, so **no electrical energy is claimed**; mechanical work only.
- Perfect noise-free state measurement; no delays; sampled-data control at 1 kHz with zero-order hold. Identification (E15) assumes noise-free kinematics.
- Controller comparisons depend on fixed gains that were not optimised; the E06 crossover and the PID-vs-CT rankings are configuration-specific.
- Slotine-Li guarantees need no saturation and continuous-time adaptation; implemented as forward-Euler at the control rate with a projection box. Parameters did not converge in the experiments, and the 7-parameter base set cannot separate all physical parameters.
- Numerical: errors measured against a numerical (not exact) reference; one non-stiff motion; Radau/stiff regimes not explored; wall times are single-machine.
- Statistics: quick-profile Monte Carlo uses N = 30; observed extremes are not worst-case bounds; Spearman screening is not a variance decomposition; the `full` profile was not run.
- E05's design was modified after a first result exposed cancellation (disclosed); E17 is not implemented.
- Not tested: the interactive widget UI itself, Colab execution, `ruff`/`mypy` (tools unavailable offline), Hypothesis tests (library unavailable), and Python versions other than 3.12.

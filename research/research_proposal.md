# Research proposal (summary)

**Problem.** Controllers rely on a model; the plant never matches it exactly. How does mismatch in mass, inertia, centre of mass and friction
degrade tracking, which control structures tolerate it, and how reliable are the simulations used to study it?

**Approach.** Derive and symbolically verify the planar 2R dynamics (Lagrange), implement a deterministic simulator with several integrators,
implement PID, computed-torque and Slotine-Li adaptive controllers, build an uncertainty framework (deterministic, bounded, random, correlated,
time-varying) and run experiments E01-E18 (E17 planned) under fixed gains, a shared trajectory suite and identical metrics.

**Deliverables.** An open-source package, reproducible experiments with configs and data, nine notebooks, tests, and documentation of limitations.

**Not claimed.** Hardware sim-to-real transfer, novelty of the individual methods (all are established), or general conclusions beyond this robot and these gains.
Hardware validation would need measured parameters and trajectories from a physical arm, torque/velocity sensing with noise and delay, actuator models
(saturation, friction, backlash, electrical dynamics), and comparison of predicted and measured motion.

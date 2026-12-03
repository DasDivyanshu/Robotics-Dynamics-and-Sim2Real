# Future directions (not done)
- **Hardware validation (required for any sim-to-real claim):** measure parameters of a physical 2R arm, record trajectories and torques, compare predicted vs measured motion, model actuator dynamics.
- **E17** initial-condition sensitivity (planned only).
- Full-profile runs (`--profile full`) were not executed in the development environment; larger Monte Carlo samples (N = 300) would tighten E14/E13 estimates.
- Better-justified gain selection (for example optimisation under a fixed protocol) to test how conclusions depend on gains.
- Robust/sliding-mode and composite adaptive laws; adaptation with noise and filtered regressors; saturation-aware adaptation.
- Motor electrical model and energy consumption; stiction models; flexible joints.
- Stiff regimes (very high gains, contact) where Radau-type solvers become relevant.
- Sampling-rate effects on the stability map of E10 on a finer (omega*dt) grid; analytical stability analysis of the sampled-data loop.

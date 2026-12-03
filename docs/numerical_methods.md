# Numerical methods

State `x = [q, qd]`; `qdd = a(t, q, qd)` from forward dynamics with the torque held constant over each step (zero-order hold).

| Method | Scheme | Order | Notes |
|---|---|---|---|
| `euler` | `q+ = q + h qd`, `qd+ = qd + h a` | 1 | explicit; energy grows for this system |
| `semi_implicit` | `qd+ = qd + h a`, `q+ = q + h qd+` | 1 | not symplectic here (velocity-dependent forces, non-separable Hamiltonian), so energy still drifts |
| `rk4` | classical Runge-Kutta | 4 | default |
| `RK45`, `DOP853`, `Radau`, `LSODA`, `BDF`, `RK23` | SciPy `solve_ivp` | adaptive | free motion over the whole interval; per control interval in closed loop (slower) |

DOP853 is the high-accuracy reference (`rtol 1e-13`, `atol 1e-14`) in E09 and notebook 05; it is **itself a numerical solution, not exact truth**. Radau is supported, but no stiff regime is investigated.
**Step size.** Error scales like `h^p` only in the asymptotic regime; E09 shows Euler errors above 1 rad at coarse `h` where no order applies. **Tolerance** is not error (E09: RK45 at `rtol 1e-3` gave 0.65 rad).
**Energy drift** = `max|E - E0| / scale` (`analysis/energy_analysis.py`). **Stability.** In closed loop, the discrete loop depends on both control sampling and integrator; E10 shows RK4 diverging at `omega_n dt = 2` while Euler did not - an artefact of Euler's truncation error (see E10 interpretation).
**Divergence** is never hidden: the engine raises `SimulationDiverged` (or truncates with a flag when asked) if the state is non-finite or `|qd| > 1e5`.
**Cost.** Use right-hand-side evaluation counts (hardware independent); wall time includes per-sample post-processing.
**Optimisation.** Dynamics use small NumPy arrays (~13 microseconds per evaluation); a closed-loop 3 s run at 1 kHz takes about 0.5 s. No numerical shortcut was introduced that would change results.

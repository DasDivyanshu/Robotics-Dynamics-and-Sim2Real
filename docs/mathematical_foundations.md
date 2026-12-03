# Mathematical foundations

Notation: SI units, radians. `c_i = cos q_i`, `s_i = sin q_i`, `c_12 = cos(q1+q2)`, `s_12 = sin(q1+q2)`. x right, y up, gravity `-y`.
`q1` is the angle of link 1 from +x; `q2` is relative to link 1 (so link 2 has absolute angle `q1+q2`).
Each statement below names the implementing module and the test that checks it.

## 1. Forward kinematics  (`kinematics/forward.py`)
`x_E = l1 c_1 + l2 c_12`, `y_E = l1 s_1 + l2 s_12`, tool angle `phi = q1 + q2`. Workspace: annulus `|l1 - l2| <= r <= l1 + l2`.

## 2. Inverse kinematics  (`kinematics/inverse.py`)
Law of cosines: `cos q2 = (x^2 + y^2 - l1^2 - l2^2) / (2 l1 l2) =: D`. Reachable iff `|D| <= 1`. `q2 = +-arccos D` (q2 > 0 elbow-down, q2 < 0 elbow-up),
`q1 = atan2(y, x) - atan2(l2 s_2, l1 + l2 c_2)`. Unreachable targets raise `ReachabilityError`; a target at the base with `l1 = l2` raises `SingularityError`.
Tests: forward/inverse round trip for both branches, unreachable and boundary cases.

## 3. Jacobian  (`kinematics/jacobian.py`)
`xdot_E = J qdot`, `J = [[-l1 s_1 - l2 s_12, -l2 s_12], [l1 c_1 + l2 c_12, l2 c_12]]`, `det J = l1 l2 sin q2`. Singular for `q2 = 0, pi`.
`Jdot` is used for Cartesian accelerations: `qdd = J^-1 (xdd - Jdot qd)`. Tests: finite-difference agreement; `det J` identity (E16 shows 8e-17 deviation).

## 4. Kinetic and potential energy  (`dynamics/energy.py`, `dynamics/lagrangian.py`)
COM positions: `r1 = c1 (c_1, s_1)`, `r2 = l1 (c_1, s_1) + c2 (c_12, s_12)` (here `c1, c2` are COM distances).
`|r1'|^2 = c1^2 q1'^2`; `|r2'|^2 = l1^2 q1'^2 + c2^2 (q1'+q2')^2 + 2 l1 c2 cos q2 q1'(q1'+q2')` (the cross term is `l1 c2 q1'(q1'+q2')(s_1 s_12 + c_1 c_12) = l1 c2 q1'(q1'+q2') cos q2`).

`T = 1/2 m1 |r1'|^2 + 1/2 I1 q1'^2 + 1/2 m2 |r2'|^2 + 1/2 I2 (q1'+q2')^2`  (translational + rotational),
`V = m1 g y1 + m2 g y2 = (m1 c1 + m2 l1) g s_1 + m2 c2 g s_12`  (zero at base height).

## 5. Lagrangian and Euler-Lagrange equations
`L = T - V`, `d/dt(dL/dq_i') - dL/dq_i = Q_i`, with `Q = tau - F(qd)` (actuator torque minus friction; an external generalised force adds `tau_ext`).

## 6. Mass, Coriolis and gravity terms  (`mass_matrix.py`, `coriolis.py`, `gravity.py`)
`T = 1/2 qd^T M qd` gives
`M11 = I1 + I2 + m1 c1^2 + m2 (l1^2 + c2^2 + 2 l1 c2 cos q2)`, `M12 = M21 = I2 + m2 (c2^2 + l1 c2 cos q2)`, `M22 = I2 + m2 c2^2`.
With `h = m2 l1 c2 sin q2` and the Christoffel symbols `c_ijk = 1/2 (dM_kj/dq_i + dM_ki/dq_j - dM_ij/dq_k)` (only `q2` matters):
`C = [[-h q2', -h (q1'+q2')], [h q1', 0]]`, so `C qd = [-h (2 q1' q2' + q2'^2), h q1'^2]`.
With this `C`, `Mdot - 2C` is skew-symmetric (tested, so the passivity property used by adaptive control holds).
`G = dV/dq = [(m1 c1 + m2 l1) g c_1 + m2 c2 g c_12, m2 c2 g c_12]` (tested against the numerical gradient of `V`).
**Independent verification:** `dynamics/lagrangian.py` derives `M`, `C qd`, `G`, `T`, `V` with SymPy straight from the COM positions; `tests/validation/test_symbolic_agreement.py`
compares the numerical code to it at random states (agreement ~1e-12). The expressions given in the project specification were confirmed this way; no correction was needed.

## 7. Friction  (`dynamics/friction.py`)
Baseline viscous `F = B qd`, `B = diag(b1, b2)`. Optional Coulomb `F_c tanh(qd / eps)` (default `eps = 0.01 rad/s`): the true `sign(qd)` is discontinuous
at zero, which an ODE solver cannot integrate accurately; `tanh` smooths it over a boundary layer of width `eps`, which means stiction is not modelled and a joint under a small load creeps slowly. Dissipation `F.qd >= 0` is tested.
Experiments state which model they use (E04 uses both and labels them).

## 8. Energy balance  (`state.py`, `analysis/metrics.py`)
`E = T + V`. From `M qdd + C qd + G + F = tau + tau_ext` and the skew-symmetry of `Mdot - 2C`:
`dE/dt = (tau + tau_ext).qd - F.qd`, hence `E(t) - E(0) = W_act + W_ext - W_fric` with `W_act = integral tau.qd dt` (signed), `W_fric = integral F.qd dt >= 0`.
Unforced and frictionless: `E` is constant, approximately in simulation. `J_tau = integral tau^T tau dt` is a control-effort measure, not an energy. No electrical model exists, so no electrical energy is claimed.
For zero-order-hold torque, `W_act = sum tau_k . (q_{k+1} - q_k)` exactly; friction work uses the trapezoid rule (this is the dominant part of the ~2e-5 J balance residual in E01).

## 9. Computed-torque control  (`control/computed_torque.py`)
`tau = M^(q) a + C^(q,qd) qd + G^(q) + F^(qd)`, `a = qdd_d + Kd (qd_d - qd) + Kp (q_d - q)`. If the model is exact, `e'' + Kd e' + Kp e = 0` for `e = q_d - q`.
With mismatch, `e'' + Kd e' + Kp e = M^-1 [(M - M^) a + (h - h^)]`, `h = C qd + G + F`: the model error acts as a disturbance on the error dynamics.

## 10. PID  (`control/pid.py`)
`u = Kp e + Ki integral(e) + Kd d_f`, `d_f` = first-order filtered velocity error, conditional-integration anti-windup, integral clamp.

## 11. Slotine-Li adaptive control  (`control/adaptive/`)
**Linear parameterisation** `M a + C v + G + B v = Y(q, qd, v, a) theta` with the 7-vector
`theta = (I1+I2+m1 c1^2+m2(l1^2+c2^2),  I2+m2 c2^2,  m2 l1 c2,  (m1 c1 + m2 l1) g,  m2 c2 g,  b1,  b2)` so that
`M11 = th1 + 2 th3 cos q2`, `M12 = th2 + th3 cos q2`, `M22 = th2`, `h = th3 sin q2`. `regressor.py` implements `Y`; the test `test_regressor_reproduces_dynamics` checks `Y theta` against the independent `M a + C v + G + B v` at random states.
These five inertial combinations form a base (minimal) set: the physical inertial parameters `(m1, m2, c1, c2, I1, I2, l1)` cannot all be recovered individually.

**Control law.** `e = q - q_d`, `Lambda > 0`, `qr' = qd_d - Lambda e`, `qr'' = qdd_d - Lambda e'`, `s = qd - qr' = e' + Lambda e`,
`tau = Y(q, qd, qr', qr'') theta_hat - K s`, `theta_hat' = -Gamma Y^T s`, `Gamma = Gamma^T > 0`, `K >= 0`.

**Lyapunov analysis.** Let `theta~ = theta_hat - theta`. Substituting and using `qd = s + qr'`: `M s' + C s = Y theta~ - (K + B) s` (the `B s` term comes from friction acting on `s`).
With `V = 1/2 s^T M s + 1/2 theta~^T Gamma^-1 theta~` and `Mdot = C + C^T`: `V' = -s^T (K + B) s <= 0`.
Hence `s` and `theta~` are bounded, `V` is non-increasing, and by Barbalat's lemma `s -> 0`, so `e -> 0` and `e' -> 0` (**tracking convergence**).
**Parameter convergence** (`theta_hat -> theta`) additionally needs persistent excitation (`Y` must keep full rank over time); tracking error going to zero does not imply it. Identifiability of each parameter is a property of the trajectory (E15, E18).
**Projection.** `theta_hat` is clipped to a box; if the true `theta` lies inside the box this is a convex projection and `V' <= 0` is preserved.
**What the guarantees do not cover:** torque saturation, measurement noise, unmodelled dynamics, the discretisation used here (forward-Euler adaptation at 1 kHz with zero-order-hold control), and a true `theta` outside the projection box.
Tests: `test_slotine_li_improves_over_frozen_parameters_and_is_lyapunov_decreasing` (V non-increasing up to a small discretisation tolerance) and `test_adaptive_tracking_convergence_is_not_parameter_convergence` (a constant reference tracks while some parameters stay wrong).

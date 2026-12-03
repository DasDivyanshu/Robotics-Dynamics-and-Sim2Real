"""Builds interactive/*.ipynb (nbformat 4 JSON, no outputs). Run scripts/run_notebooks.py afterwards to execute
them headlessly and embed outputs for GitHub preview."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "interactive"
OWNER_REPO = "DasDivyanshu/robot-dynamics-sim2real"
REPO = f"https://github.com/{OWNER_REPO}"

SETUP = f'''# Setup: works from a repository checkout, after `pip install -e .`, or on Google Colab.
import sys, pathlib, subprocess
try:
    import robot_dynamics
except ImportError:
    here = pathlib.Path.cwd().resolve()
    for cand in (here, here.parent, here.parent.parent):
        if (cand / "src" / "robot_dynamics").exists():
            sys.path.insert(0, str(cand / "src")); break
    else:  # fresh environment (e.g. Colab): install from GitHub
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "git+{REPO}.git"])
    import robot_dynamics
import numpy as np, matplotlib.pyplot as plt
from robot_dynamics import ManipulatorParameters, ParameterError
from robot_dynamics.visualization import interactive, animate_result, show_animation, draw_arm, workspace_patch, plot_tracking
%matplotlib inline
plt.rcParams["figure.dpi"] = 80
'''

BUILD = '''def build_params(l1=0.5, l2=0.4, m1=1.5, m2=1.0, c1_frac=0.5, c2_frac=0.5, inertia_scale=1.0, b=0.2, g=9.81):
    """Validated parameters. inertia_scale = 1 is a uniform rod (I = m l^2 / 12 about its COM)."""
    try:
        return ManipulatorParameters(l1=l1, l2=l2, m1=m1, m2=m2, c1=c1_frac * l1, c2=c2_frac * l2,
                                     I1=inertia_scale * m1 * l1**2 / 12, I2=inertia_scale * m2 * l2**2 / 12,
                                     b1=b, b2=b, g=g)
    except ParameterError as exc:
        print("Invalid physical parameters:", exc)
        return None
'''

def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}

HEADER = lambda n, title, aim: md(f"""# {n}. {title}
{aim}

*Interactive controls need Jupyter or Google Colab (GitHub's preview shows the saved default-parameter outputs only).
Every plot is computed from the `robot_dynamics` package when you change a control; nothing is pre-recorded.*
[Open in Colab](https://colab.research.google.com/github/{OWNER_REPO}/blob/main/interactive/@@NB@@.ipynb)""")

PARAM_TABLE = """**Parameters and units (SI):** link length `l` [m], mass `m` [kg], COM distance `c = c_frac * l` [m],
inertia about COM `I = inertia_scale * m l^2/12` [kg m^2], viscous friction `b` [N m s/rad], gravity `g` [m/s^2],
angles in degrees in the controls (radians internally), velocities [rad/s]. Convention: x right, y up, q1 from +x, q2 relative to link 1."""

PCTRL = {"l1": (0.2, 1.0, 0.05, 0.5), "l2": (0.2, 1.0, 0.05, 0.4), "m1": (0.2, 5.0, 0.1, 1.5), "m2": (0.2, 5.0, 0.1, 1.0),
         "c1_frac": (0.1, 0.9, 0.05, 0.5), "c2_frac": (0.1, 0.9, 0.05, 0.5), "inertia_scale": (0.2, 3.0, 0.1, 1.0),
         "b": (0.0, 1.0, 0.05, 0.2), "g": (1.0, 25.0, 0.1, 9.81)}
def ctrl_str(d): return "{" + ", ".join(f'"{k}": {v!r}' for k, v in d.items()) + "}"

NB = {}

NB["01_manipulator_explorer"] = [
 HEADER(1, "Manipulator Explorer", "Explore the planar two-link arm: change geometry, masses, centres of mass, inertia, gravity, friction and initial state, then watch the physics-driven free motion."),
 md(PARAM_TABLE + """

**Model:** `M(q) q'' + C(q,q') q' + G(q) + B q' = tau` with `tau = 0` here (the arm swings freely). Integrated with RK4 (`dt = 2 ms`). Equations: `research/mathematical_model.md`; code: `robot_dynamics.dynamics`."""),
 code(SETUP), code(BUILD),
 code('''from robot_dynamics.simulation import Plant, simulate

def explore(l1, l2, m1, m2, c1_frac, c2_frac, inertia_scale, b, g, q1_deg, q2_deg, w1, w2, duration, animate):
    p = build_params(l1, l2, m1, m2, c1_frac, c2_frac, inertia_scale, b, g)
    if p is None:
        return
    res = simulate(Plant(p), None, None, [np.radians(q1_deg), np.radians(q2_deg), w1, w2], duration, 2e-3, "rk4")
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    workspace_patch(ax[0], l1, l2)
    for k in np.linspace(0, len(res.t) - 1, 8).astype(int):
        draw_arm(ax[0], res.q[k], l1, l2, color=plt.cm.viridis(k / len(res.t)), alpha=0.35 + 0.6 * k / len(res.t), lw=2)
    ax[0].plot(res.ee_pos[:, 0], res.ee_pos[:, 1], "r-", lw=0.8)
    R = 1.1 * (l1 + l2); ax[0].set_xlim(-R, R); ax[0].set_ylim(-R, R); ax[0].set_aspect("equal"); ax[0].grid(alpha=.3)
    ax[0].set_title("snapshots (dark -> light = early -> late), shaded = workspace")
    ax[1].plot(res.t, np.degrees(res.q)); ax[1].set_ylabel("joint angles [deg]"); ax[1].legend(["q1", "q2"])
    ax[2].plot(res.t, res.ee_pos); ax[2].set_ylabel("end effector [m]"); ax[2].legend(["x_E", "y_E"])
    for a in ax[1:]: a.set_xlabel("t [s]"); a.grid(alpha=.3)
    plt.show()
    print(f"I1 = {p.I1:.4g}, I2 = {p.I2:.4g} kg m^2; c1 = {p.c1:.3g} m, c2 = {p.c2:.3g} m; final energy change = {res.energy[-1]-res.energy[0]:+.4g} J (friction dissipates)")
    if animate:
        show_animation(animate_result(res, l1, l2, stride=10))

controls = {**''' + ctrl_str(PCTRL) + ''', "q1_deg": (-180, 180, 5, 30), "q2_deg": (-170, 170, 5, 60),
            "w1": (-5, 5, 0.1, 0.0), "w2": (-5, 5, 0.1, 0.0), "duration": (0.5, 6.0, 0.5, 3.0), "animate": (False,)}
interactive(explore, controls)'''),
 md("""**Interpreting the result.** With friction `b = 0` and RK4, the total energy stays constant to numerical accuracy (see the printed energy change); with `b > 0` energy is lost steadily. Heavier or longer second links change the coupling between joints, so the motion becomes visibly less like two independent pendulums.

**Limitations:** rigid planar links, viscous friction only, no actuator, no joint limits. Invalid physical parameters (for example inertia above the slender-link bound `m c (l - c)`) are rejected with a message."""),
]

NB["02_kinematics_explorer"] = [
 HEADER(2, "Kinematics Explorer", "Forward and inverse kinematics, Jacobian, velocity mapping, singularities and workspace boundaries."),
 md("""**Equations.** `x_E = l1 cos q1 + l2 cos(q1+q2)`, `y_E = l1 sin q1 + l2 sin(q1+q2)`; `xdot_E = J(q) qdot` with
`J = [[-l1 s1 - l2 s12, -l2 s12], [l1 c1 + l2 c12, l2 c12]]`, `det J = l1 l2 sin q2` (singular at q2 = 0 or pi: arm stretched or folded).
IK: `cos q2 = (x^2 + y^2 - l1^2 - l2^2) / (2 l1 l2)`; q2 > 0 is *elbow-down*, q2 < 0 *elbow-up*. Code: `robot_dynamics.kinematics`.
Angles in degrees in the controls."""),
 code(SETUP),
 code('''from robot_dynamics.kinematics import (forward_kinematics, inverse_kinematics, jacobian, manipulability, is_singular,
                                       ReachabilityError, SingularityError)

def kin(l1, l2, q1_deg, q2_deg, qd1, qd2, tx, ty, elbow):
    q = np.radians([q1_deg, q2_deg])
    x, y, phi = forward_kinematics(q, l1, l2)
    J = jacobian(q, l1, l2); v = J @ np.array([qd1, qd2])
    print(f"FK: end effector = ({x:.4f}, {y:.4f}) m, tool angle = {np.degrees(phi):.1f} deg")
    print("Jacobian J(q) =\\n", np.array2string(J, precision=4, suppress_small=True))
    print(f"end-effector velocity J qdot = ({v[0]:.4f}, {v[1]:.4f}) m/s;  |det J| = {manipulability(q, l1, l2):.4g} m^2;  singular: {is_singular(q, l1, l2, 1e-3)}")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    workspace_patch(ax[0], l1, l2); draw_arm(ax[0], q, l1, l2, label="FK pose")
    ax[0].annotate("", xy=(x + 0.3 * v[0], y + 0.3 * v[1]), xytext=(x, y), arrowprops=dict(arrowstyle="->", color="tab:green", lw=2))
    try:
        qik = inverse_kinematics(tx, ty, l1, l2, elbow)
        draw_arm(ax[0], qik, l1, l2, color="tab:orange", alpha=0.7, label=f"IK ({elbow}): q = ({np.degrees(qik[0]):.1f}, {np.degrees(qik[1]):.1f}) deg")
        print("IK solution (deg):", np.degrees(qik).round(2), " FK check:", forward_kinematics(qik, l1, l2)[:2].round(6))
    except (ReachabilityError, SingularityError) as exc:
        print("IK:", exc)
    ax[0].plot([tx], [ty], "k*", ms=12, label="target"); R = 1.1 * (l1 + l2)
    ax[0].set_xlim(-R, R); ax[0].set_ylim(-R, R); ax[0].set_aspect("equal"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=7, loc="lower left")
    q2s = np.linspace(-np.pi + 0.01, np.pi - 0.01, 400)
    ax[1].plot(np.degrees(q2s), [manipulability([q[0], s], l1, l2) for s in q2s], label="|det J| = l1 l2 |sin q2|")
    ax[1].axvline(q2_deg, color="r", ls=":"); ax[1].set_xlabel("q2 [deg]"); ax[1].set_ylabel("|det J| [m^2]"); ax[1].grid(alpha=.3); ax[1].legend()
    ax[1].set_title("singularities where |det J| -> 0")
    plt.show()

interactive(kin, {"l1": (0.2, 1.0, 0.05, 0.5), "l2": (0.2, 1.0, 0.05, 0.4), "q1_deg": (-180, 180, 5, 30), "q2_deg": (-170, 170, 5, 60),
                  "qd1": (-3, 3, 0.1, 0.5), "qd2": (-3, 3, 0.1, 0.5), "tx": (-1.0, 1.0, 0.02, 0.5), "ty": (-1.0, 1.0, 0.02, 0.3),
                  "elbow": (["up", "down"], "up")})'''),
 md("""**Interpretation.** Near `q2 = 0` or `180 deg` the determinant goes to zero: some Cartesian directions need unbounded joint speeds (see experiment E16). Targets outside `|l1 - l2| <= r <= l1 + l2` raise an explicit `ReachabilityError` rather than returning a misleading angle. **Limitation:** planar position kinematics only; no joint limits or collisions."""),
]

NB["03_dynamics_explorer"] = [
 HEADER(3, "Dynamics Explorer", "Inspect M(q), C(q, qdot), G(q) and friction at any state, compute the joint acceleration for an applied torque, and simulate the response."),
 md(PARAM_TABLE + """

`M(q) qdd = tau - C(q,qd) qd - G(q) - F(qd)`. `M` is symmetric positive definite; `G = dV/dq`; `Mdot - 2C` is skew-symmetric (tested). Code: `robot_dynamics.dynamics`; derivation: `research/mathematical_model.md`."""),
 code(SETUP), code(BUILD),
 code('''from robot_dynamics.dynamics import mass_matrix, coriolis_matrix, gravity_vector, friction_vector, forward_dynamics
from robot_dynamics.control import OpenLoopTorque
from robot_dynamics.simulation import Plant, simulate

def dyn(l1, l2, m1, m2, c1_frac, c2_frac, inertia_scale, b, g, q1_deg, q2_deg, w1, w2, tau1, tau2, coulomb):
    p = build_params(l1, l2, m1, m2, c1_frac, c2_frac, inertia_scale, b, g)
    if p is None:
        return
    q, qd, tau = np.radians([q1_deg, q2_deg]), np.array([w1, w2]), np.array([tau1, tau2])
    M, C, G = mass_matrix(q, p), coriolis_matrix(q, qd, p), gravity_vector(q, p)
    cb = np.array([coulomb, coulomb]) if coulomb > 0 else None
    F = friction_vector(qd, p, cb)
    qdd = forward_dynamics(q, qd, tau, p, coulomb=cb)
    ev = np.linalg.eigvalsh(M)
    print("M(q) =\\n", np.array2string(M, precision=4), f"\\n eigenvalues {ev.round(4)} (positive definite: {bool(np.all(ev > 0))})")
    print("C(q,qd) =\\n", np.array2string(C, precision=4), "\\nG(q) =", G.round(4), " F(qd) =", F.round(4))
    print(f"joint accelerations qdd = {qdd.round(4)} rad/s^2")
    res = simulate(Plant(p, coulomb=None if cb is None else cb), OpenLoopTorque(lambda t: tau), None, [q[0], q[1], w1, w2], 1.5, 2e-3, "rk4")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(res.t, np.degrees(res.q)); ax[0].set_ylabel("q [deg]"); ax[0].legend(["q1", "q2"])
    ax[1].plot(res.t, res.qdd); ax[1].set_ylabel("qdd [rad/s^2]"); ax[1].legend(["qdd1", "qdd2"])
    for a in ax: a.set_xlabel("t [s]"); a.grid(alpha=.3)
    ax[0].set_title("response to a constant torque"); plt.show()

interactive(dyn, {**''' + ctrl_str(PCTRL) + ''', "q1_deg": (-180, 180, 5, 30), "q2_deg": (-170, 170, 5, 60), "w1": (-5, 5, 0.1, 1.0), "w2": (-5, 5, 0.1, -0.5),
                   "tau1": (-20, 20, 0.5, 0.0), "tau2": (-10, 10, 0.5, 0.0), "coulomb": (0.0, 1.0, 0.05, 0.0)})'''),
 md("""**Interpretation.** At rest (`qd = 0`) only `G` and the applied torque matter; the Coriolis/centrifugal term `C qd` grows with the square of velocity and couples the joints through `sin q2`. A small second-link inertia makes joint 2 very sensitive to torque errors (see E04). **Limitation:** the optional Coulomb term is regularised with tanh (width 0.01 rad/s); static friction is not modelled."""),
]

NB["04_energy_explorer"] = [
 HEADER(4, "Energy Explorer", "Kinetic, potential and total mechanical energy, friction dissipation, actuator work and the energy balance."),
 md("""`T = 1/2 qd^T M qd`, `V = (m1 c1 + m2 l1) g sin q1 + m2 c2 g sin(q1+q2)`, `E = T + V`.
Balance (constant parameters): `E(t) - E(0) = W_actuator + W_external - W_friction`, with `W_act = integral tau.qd dt` (signed, exact for sample-and-hold torque) and `W_fric = integral F(qd).qd dt >= 0`.
`J_tau = integral tau^T tau dt` is a control-effort measure, **not** an energy. No motor/electrical model, so no electrical energy is claimed. Code: `robot_dynamics.dynamics.energy`, `robot_dynamics.state`."""),
 code(SETUP), code(BUILD),
 code('''from robot_dynamics.control import OpenLoopTorque
from robot_dynamics.simulation import Plant, simulate

def energy(b, tau_amp, tau_freq, q1_deg, q2_deg, duration, method):
    p = build_params(b=b)
    if p is None:
        return
    tau = lambda t: np.array([tau_amp * np.sin(2 * np.pi * tau_freq * t), 0.3 * tau_amp * np.cos(2 * np.pi * tau_freq * t)])
    res = simulate(Plant(p), OpenLoopTorque(tau), None, [np.radians(q1_deg), np.radians(q2_deg), 0, 0], duration, 1e-3, method)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(res.t, res.kinetic, label="T"); ax[0].plot(res.t, res.potential, label="V"); ax[0].plot(res.t, res.energy, "k", label="E = T + V"); ax[0].set_ylabel("energy [J]"); ax[0].legend()
    ax[1].plot(res.t, res.work_actuator, label="actuator work"); ax[1].plot(res.t, -res.work_friction, label="- friction dissipation")
    ax[1].plot(res.t, res.energy - res.energy[0], "k--", label="E(t) - E(0)"); ax[1].legend(); ax[1].set_ylabel("[J]")
    ax[2].semilogy(res.t, np.abs(res.energy_balance_residual) + 1e-16); ax[2].set_ylabel("|energy balance residual| [J]")
    for a in ax: a.set_xlabel("t [s]"); a.grid(alpha=.3)
    plt.show()
    print(f"max |balance residual| = {np.max(np.abs(res.energy_balance_residual)):.3g} J  (numerical error, not zero)")

interactive(energy, {"b": (0.0, 1.0, 0.05, 0.2), "tau_amp": (0.0, 15.0, 0.5, 5.0), "tau_freq": (0.1, 3.0, 0.1, 0.5),
                     "q1_deg": (-90, 90, 5, 30), "q2_deg": (-150, 150, 5, 60), "duration": (1.0, 8.0, 0.5, 4.0),
                     "method": (["rk4", "semi_implicit", "euler"], "rk4")})'''),
 md("""**Interpretation.** Set `tau_amp = 0` and `b = 0` to see conservation of `E`: with RK4 the drift is tiny, with `euler` it grows visibly. With friction on, `E(t) - E(0)` follows `W_act - W_fric` to numerical accuracy. **Limitation:** conservation is only approximate in any numerical integration; do not read the residual as zero."""),
]

NB["05_numerical_methods"] = [
 HEADER(5, "Numerical Methods Laboratory", "Compare explicit Euler, semi-implicit Euler, RK4 and DOP853 (adaptive) on the unforced frictionless arm."),
 md("""The reference is a DOP853 solution with `rtol = 1e-12, atol = 1e-13` - **itself numerical, not exact truth**. Error = `max_t |q(t) - q_ref(t)|` at common sample times. Cost is shown as right-hand-side evaluations (hardware independent) and wall time (includes output post-processing). Expected orders: Euler 1, semi-implicit Euler 1, RK4 4. Code: `robot_dynamics.simulation`; experiment E09/E10 use the same tools."""),
 code(SETUP),
 code('''import time
from robot_dynamics.simulation import Plant, simulate, simulate_free_scipy
from robot_dynamics.analysis.energy_analysis import relative_energy_drift
from robot_dynamics.analysis.convergence import observed_order
P = ManipulatorParameters(l1=0.5, l2=0.4, m1=1.5, m2=1.0, c1=0.25, c2=0.2, I1=1.5*0.25/12, I2=1.0*0.16/12, b1=0.0, b2=0.0)
X0 = [0.5, 0.8, 0.0, 0.0]

def lab(duration, log10_dt, log10_rtol):
    dt, rtol = 10.0**log10_dt, 10.0**log10_rtol
    h0 = 8 * dt                                   # reference sample spacing; every dt used below divides it
    n_int = max(1, int(duration // h0)); T = n_int * h0
    ref = simulate_free_scipy(Plant(P), X0, T, "DOP853", rtol=1e-12, atol=1e-13, n_samples=n_int + 1)
    err_at = lambda r, h: np.linalg.norm(r.q[::int(round(h0 / h))] - ref.q, axis=1)
    rows = []; fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for m in ("euler", "semi_implicit", "rk4"):
        t0 = time.perf_counter(); r = simulate(Plant(P), None, None, X0, T, dt, m); w = time.perf_counter() - t0
        err = err_at(r, dt)
        rows.append((m, err.max(), relative_energy_drift(r), int(round(T / dt)) * (4 if m == "rk4" else 1), w))
        ax[0].semilogy(np.linspace(0, T, len(err)), err + 1e-17, label=m); ax[1].plot(r.t, r.energy - r.energy[0], label=m)
    t0 = time.perf_counter(); r = simulate_free_scipy(Plant(P), X0, T, "DOP853", rtol=rtol, atol=rtol * 1e-2, n_samples=n_int + 1); w = time.perf_counter() - t0
    err = np.linalg.norm(r.q - ref.q, axis=1); rows.append(("DOP853", err.max(), relative_energy_drift(r), r.metadata["nfev"], w))
    ax[0].semilogy(np.linspace(0, T, len(err)), err + 1e-17, label="DOP853"); ax[1].plot(r.t, r.energy - r.energy[0], label="DOP853")
    ax[0].set_ylabel("|q - q_ref| [rad]"); ax[1].set_ylabel("E(t) - E(0) [J]")
    hs = np.array([dt * 4, dt * 2, dt, dt / 2])           # step refinement
    for m, mk in (("euler", "o-"), ("semi_implicit", "s-"), ("rk4", "^-")):
        es = [err_at(simulate(Plant(P), None, None, X0, T, h, m, on_divergence="truncate"), h).max()
              for h in hs]
        ax[2].loglog(hs, es, mk, label=f"{m}: order {observed_order(hs, es):.2f}")
    ax[2].set_xlabel("dt [s]"); ax[2].set_ylabel("max error [rad]"); ax[2].set_title("convergence (observed order over the four dts)")
    for a in ax: a.grid(alpha=.3, which="both"); a.legend(fontsize=7)
    ax[0].set_xlabel("t [s]"); ax[1].set_xlabel("t [s]"); plt.show()
    print(f"simulated duration T = {T:.4g} s (multiple of 8 dt so all grids align); reference = DOP853 rtol 1e-12 (numerical)")
    print(f"{'method':14s}{'max error [rad]':>17s}{'rel. energy drift':>19s}{'RHS evals':>11s}{'wall [s]':>10s}")
    for m, e, d, n, w in rows:
        print(f"{m:14s}{e:17.3e}{d:19.3e}{n:11d}{w:10.3f}")

interactive(lab, {"duration": (0.5, 4.0, 0.5, 2.0), "log10_dt": (-3.7, -2.0, 0.1, -3.0), "log10_rtol": (-12, -3, 1, -8)})'''),
 md("""**Interpretation.** Explicit and semi-implicit Euler gain or lose energy at O(dt); RK4's error falls roughly as dt^4; the adaptive solver spends evaluations where the motion is fastest. The tolerance you request is not the error you get. **Limitations:** one unforced, non-stiff, short motion; results depend on the motion. Radau is available in the engine but no stiff regime is explored here."""),
]

NB["06_model_uncertainty"] = [
 HEADER(6, "Model Uncertainty Explorer", "Make the simulated plant differ from the nominal model the controller uses, and see how dynamics, tracking and end-effector paths change."),
 md("""Plant parameters = nominal x (1 + deviation). The controller always uses the **nominal** model. Deviations in percent for masses (`m1, m2`), inertias about COM (`I1, I2`), COM distances (`c1, c2`) and viscous friction (`b1, b2`). Invalid physical sets are rejected. Code: `robot_dynamics.uncertainty`, `robot_dynamics.experiments.defaults`. Related experiments: E02-E06."""),
 code(SETUP),
 code('''import pandas as pd
from robot_dynamics.dynamics import mass_matrix, gravity_vector
from robot_dynamics.uncertainty import apply_relative
from robot_dynamics.experiments import defaults as D
from robot_dynamics.experiments.common import run_case

def unc(d_mass, d_inertia, d_com, d_friction, controller, reference, duration):
    try:
        plant = apply_relative(D.NOMINAL, {"m1": d_mass/100, "m2": d_mass/100, "I1": d_inertia/100, "I2": d_inertia/100,
                                           "c1": d_com/100, "c2": d_com/100, "b1": d_friction/100, "b2": d_friction/100})
    except ParameterError as exc:
        print("Invalid physical parameters:", exc); return
    ref = D.reference(reference)
    res, m = run_case(plant, controller, ref, duration)
    q0 = ref(0)[0]
    print(pd.DataFrame({"nominal": D.NOMINAL.as_dict(), "plant": plant.as_dict()}).T.round(4).to_string())
    dM = np.linalg.norm(mass_matrix(q0, plant) - mass_matrix(q0, D.NOMINAL)) / np.linalg.norm(mass_matrix(q0, D.NOMINAL))
    dG = np.linalg.norm(gravity_vector(q0, plant) - gravity_vector(q0, D.NOMINAL)) / np.linalg.norm(gravity_vector(q0, D.NOMINAL))
    print(f"dynamic difference at the start pose: |dM|/|M| = {dM:.3f}, |dG|/|G| = {dG:.3f}")
    print(f"RMSE = {m['rmse']:.3e} rad, max joint error = {m['max_abs_error']:.3e} rad, end-effector RMSE = {m['ee_rmse']:.3e} m")
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(res.t, res.q_ref, "k--", lw=0.8); ax[0].plot(res.t, res.q); ax[0].set_ylabel("q [rad] (dashed = reference)")
    ax[1].semilogy(res.t, np.abs(res.error) + 1e-12); ax[1].set_ylabel("|joint error| [rad]")
    ax[2].plot(res.ee_pos_ref[:, 0], res.ee_pos_ref[:, 1], "k--", label="reference path"); ax[2].plot(res.ee_pos[:, 0], res.ee_pos[:, 1], label="actual path")
    ax[2].set_aspect("equal"); ax[2].legend(); ax[2].set_xlabel("x [m]"); ax[2].set_ylabel("y [m]")
    for a in ax[:2]: a.set_xlabel("t [s]")
    for a in ax: a.grid(alpha=.3)
    plt.show()

interactive(unc, {"d_mass": (-50, 100, 5, 20), "d_inertia": (-50, 200, 10, 0), "d_com": (-30, 30, 5, 0), "d_friction": (-100, 500, 25, 0),
                  "controller": (["computed_torque", "pid", "adaptive"], "computed_torque"),
                  "reference": (["sine", "sine_low", "sine_high", "multisine", "p2p", "cartesian"], "sine"), "duration": (1.0, 6.0, 0.5, 3.0)})'''),
 md("""**Interpretation.** Computed torque is exact for a matched model (RMSE at the sampled-data floor) and its error grows with the mismatch; a model-free PID changes much less. Try `d_com`: shifting the COM affects gravity and coupling terms strongly (E03). **Limitations:** deterministic deviations of a planar rigid model; both models are simulations, so this is a computational analogue of the sim-to-real gap, not hardware transfer."""),
]

NB["07_controller_laboratory"] = [
 HEADER(7, "Controller Laboratory", "Compare PID, computed-torque and Slotine-Li adaptive control under the same reference, plant, initial state, torque limit and metrics."),
 md("""All controllers run on the **same** plant with the same reference, initial state, limits and sampling. Gains scale a fixed baseline (`robot_dynamics.experiments.defaults`): PID `Kp, Ki, Kd` x scale; computed torque `Kp x scale^2, Kd x scale`; Slotine-Li `Lambda, K` x scale. Torque limit applies to all. The PID uses conditional-integration anti-windup. Plant mismatch scales masses, inertias and friction by `(1 + s)`."""),
 code(SETUP),
 code('''from robot_dynamics.experiments import defaults as D
from robot_dynamics.experiments.common import run_case

def lab(mismatch_pct, tau_limit, gain_scale, reference, duration):
    plant = D.mismatch(D.NOMINAL, mismatch_pct / 100)
    ref = D.reference(reference); s = gain_scale
    kw = {"pid": dict(kp=list(np.array(D.PID_GAINS["kp"]) * s), ki=list(np.array(D.PID_GAINS["ki"]) * s), kd=list(np.array(D.PID_GAINS["kd"]) * s)),
          "computed_torque": dict(kp=list(np.array(D.CT_GAINS["kp"]) * s**2), kd=list(np.array(D.CT_GAINS["kd"]) * s)),
          "adaptive": dict(lam=list(np.array(D.SL_GAINS["lam"]) * s), k=list(np.array(D.SL_GAINS["k"]) * s))}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4)); rows = []
    for c in ("pid", "computed_torque", "adaptive"):
        res, m = run_case(plant, c, ref, duration, tau_limit=[tau_limit, tau_limit], ctrl_kwargs=kw[c])
        ax[0].semilogy(res.t, np.linalg.norm(res.error, axis=1) + 1e-12, label=c); ax[1].plot(res.t, res.tau_applied[:, 0], label=c)
        ax[2].plot(res.t, res.saturated.any(axis=1).cumsum() * 1e-3, label=c)
        rows.append((c, m["rmse"], m["ee_rmse"], m["peak_tau"], m["sat_fraction"], m["J_tau"]))
    ax[0].set_ylabel("|e| [rad]"); ax[1].set_ylabel("joint-1 torque [N m]"); ax[1].axhline(tau_limit, color="k", ls=":"); ax[1].axhline(-tau_limit, color="k", ls=":")
    ax[2].set_ylabel("cumulative saturation time [s]")
    for a in ax: a.set_xlabel("t [s]"); a.grid(alpha=.3, which="both"); a.legend(fontsize=7)
    plt.show()
    print(f"{'controller':16s}{'RMSE [rad]':>12s}{'ee RMSE [m]':>13s}{'peak tau':>10s}{'sat frac':>10s}{'J_tau':>10s}")
    for r in rows:
        print(f"{r[0]:16s}{r[1]:12.3e}{r[2]:13.3e}{r[3]:10.2f}{r[4]:10.3f}{r[5]:10.1f}")

interactive(lab, {"mismatch_pct": (-50, 100, 5, 20), "tau_limit": (6.0, 40.0, 1.0, 40.0), "gain_scale": (0.25, 2.0, 0.05, 1.0),
                  "reference": (["sine", "sine_low", "sine_high", "multisine", "p2p", "p2p_fast", "cartesian"], "sine"), "duration": (1.0, 6.0, 0.5, 3.0)})'''),
 md("""**Interpretation.** See experiments E06-E08 and E12 for the systematic versions. Adaptive control's guarantees assume no torque saturation; when the limit is low the adaptive law can behave poorly. **Limitations:** gains are baselines, not optimised per scenario; comparisons depend on those gains."""),
]

NB["08_adaptive_control"] = [
 HEADER(8, "Adaptive Control Laboratory", "Watch the Slotine-Li controller adapt: parameter estimates, tracking error and a Lyapunov function, for different excitation."),
 md("""With `e = q - q_d`, `s = e' + Lambda e`, `tau = Y theta_hat - K s`, `theta_hat' = -Gamma Y^T s` and the 7-parameter base set `theta = (I1+I2+m1c1^2+m2(l1^2+c2^2), I2+m2c2^2, m2 l1 c2, (m1c1+m2 l1)g, m2 c2 g, b1, b2)`.
`V = 1/2 s^T M s + 1/2 theta~^T Gamma^-1 theta~` has `V' = -s^T (K + B) s <= 0` without saturation, giving tracking convergence (s -> 0). **Parameter convergence is not guaranteed**: it needs persistent excitation of the regressor `Y`. Setting `gamma_scale = 0` freezes adaptation. Code: `robot_dynamics.control.adaptive`; experiments E07, E15, E18."""),
 code(SETUP),
 code('''from robot_dynamics.experiments import defaults as D
from robot_dynamics.experiments.common import run_case
from robot_dynamics.control.adaptive import params_to_theta, regressor, THETA_NAMES
from robot_dynamics.dynamics import mass_matrix

def adapt(mismatch_pct, gamma_scale, reference, duration):
    plant = D.mismatch(D.NOMINAL, mismatch_pct / 100); th = params_to_theta(plant)
    gam = list(np.array(D.SL_GAINS["gamma"]) * gamma_scale)
    res, m = run_case(plant, "adaptive", D.reference(reference), duration, ctrl_kwargs={"gamma": gam})
    thh = res.controller_state["theta_hat"]; s = res.controller_state["s"]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    ax[0].semilogy(res.t, np.linalg.norm(res.error, axis=1) + 1e-12); ax[0].set_ylabel("|tracking error| [rad]")
    for j, n in enumerate(THETA_NAMES): ax[1].plot(res.t, thh[:, j] / th[j], label=n)
    ax[1].axhline(1, color="k", ls=":"); ax[1].set_ylabel("theta_hat / theta_true"); ax[1].legend(fontsize=6, ncol=2)
    if gamma_scale > 0:
        g = np.array(gam); V = [0.5 * s[k] @ mass_matrix(res.q[k], plant) @ s[k] + 0.5 * np.sum((thh[k] - th) ** 2 / g) for k in range(len(res.t))]
        ax[2].semilogy(res.t, V); ax[2].set_ylabel("Lyapunov function V")
    else:
        ax[2].text(0.1, 0.5, "adaptation frozen (Gamma = 0)", transform=ax[2].transAxes)
    late = res.t >= res.t[-1] / 2
    Y = np.vstack([regressor(res.q[k], res.qd[k], res.qd[k], res.qdd[k]) for k in np.where(late)[0]]); sv = np.linalg.svd(Y * th, compute_uv=False)
    ax[3].semilogy(range(1, 8), np.maximum(sv, 1e-16), "o-"); ax[3].set_ylabel("regressor singular values (2nd half)"); ax[3].set_xlabel("index")
    for a in ax[:3]: a.set_xlabel("t [s]")
    for a in ax: a.grid(alpha=.3, which="both")
    plt.show()
    rel = np.abs(thh[-1] - th) / th
    print("final relative parameter errors:", dict(zip(THETA_NAMES, rel.round(3))))
    print(f"late-half tracking RMSE = {np.sqrt(np.mean(res.error[late]**2)):.2e} rad; smallest/largest singular value ratio = {sv[-1]/sv[0]:.2e}")
    print("NOTE: small tracking error does not imply the parameters have converged.")

interactive(adapt, {"mismatch_pct": (-50, 100, 5, 30), "gamma_scale": (0.0, 4.0, 0.25, 1.0),
                    "reference": (["hold", "sine_low", "sine", "multisine"], "sine"), "duration": (3.0, 20.0, 1.0, 10.0)})'''),
 md("""**Interpretation.** Compare `hold` (rank-deficient regressor) with `multisine`: tracking error is small in both, but parameter errors stay large for the poorly excited one (E18). **Limitations:** theoretical guarantees assume no saturation, exact measurements and continuous-time adaptation (here forward-Euler at 1 kHz); the 7-parameter base set cannot separate all physical parameters."""),
]

NB["09_monte_carlo"] = [
 HEADER(9, "Monte Carlo Laboratory", "Sample random physically valid parameter sets, run the closed loop on each, and examine the distribution of a performance metric."),
 md("""Relative deviations are sampled from the chosen distribution (spreads in percent are sigma for normal/truncated normal (truncation at 2 sigma) or half-width for uniform). Physically invalid draws are rejected and counted. Reported: mean, 95% CI of the mean, median, std, observed min/max, 5th/95th percentiles. **Observed extremes are sample extremes, not guaranteed worst cases.** Seeds make runs reproducible. Code: `robot_dynamics.uncertainty`, `robot_dynamics.analysis.statistics`; experiment E14. Default sample count is small so it stays responsive - raise `n_trials` for tighter intervals."""),
 code(SETUP),
 code('''from robot_dynamics.experiments import defaults as D
from robot_dynamics.experiments.common import run_case
from robot_dynamics.uncertainty import RandomUncertainty, sample_parameters, monte_carlo, rank_sensitivity
from robot_dynamics.analysis.statistics import summarize

def mc(n_trials, seed, sd_mass, sd_inertia, sd_com, sd_friction, distribution, controller, metric, duration):
    spread = {"m1": sd_mass/100, "m2": sd_mass/100, "I1": sd_inertia/100, "I2": sd_inertia/100, "c1": sd_com/100, "c2": sd_com/100,
              "b1": sd_friction/100, "b2": sd_friction/100}
    spec = RandomUncertainty(spread, distribution, 2.0)
    params, deltas, info = sample_parameters(D.NOMINAL, spec, int(n_trials), int(seed))
    ref = D.reference("sine")
    out = monte_carlo(lambda p: {metric: run_case(p, controller, ref, duration)[1][metric]}, params, "MC", progress=False)
    y = np.array([o.get(metric, np.nan) for o in out]); st = summarize(y)
    print(f"{info['attempts']-info['rejected']} valid / {info['rejected']} rejected draws; diverged runs: {sum(o['diverged'] for o in out)}")
    print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in st.items()})
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(y, bins=min(15, max(3, len(y)//2)), color="tab:blue", alpha=.7); ax[0].axvline(st["mean"], color="r", label="mean")
    ax[0].axvline(st["median"], color="k", ls="--", label="median"); ax[0].set_xlabel(metric); ax[0].set_ylabel("count"); ax[0].legend()
    rs = rank_sensitivity(info["names"], deltas, y)
    ax[1].bar(info["names"], [rs[n]["spearman_abs"] for n in info["names"]]); ax[1].set_ylabel("Spearman(|delta|, metric)")
    ax[1].set_title("parameter-performance relationship (screening only)")
    for a in ax: a.grid(alpha=.3)
    plt.show()

interactive(mc, {"n_trials": (5, 60, 5, 15), "seed": (0, 50, 1, 0), "sd_mass": (0, 30, 1, 10), "sd_inertia": (0, 50, 5, 10), "sd_com": (0, 20, 1, 5),
                 "sd_friction": (0, 100, 5, 30), "distribution": (["truncnormal", "normal", "uniform"], "truncnormal"),
                 "controller": (["computed_torque", "pid", "adaptive"], "computed_torque"),
                 "metric": (["rmse", "max_abs_error", "peak_tau"], "rmse"), "duration": (1.0, 4.0, 0.5, 2.0)})'''),
 md("""**Interpretation.** Compare controllers with the same seed: the distribution width differs even when the means are similar (E14). With few trials the confidence interval is wide - that is expected. **Limitations:** the sample is finite; rank correlations from a handful of draws are noisy; independent parameter draws ignore physical correlations unless you model them (see `RandomUncertainty(correlation=...)`)."""),
]

OUT.mkdir(exist_ok=True)
for name, cells in NB.items():
    cells[0]["source"] = [l.replace("@@NB@@", name) for l in cells[0]["source"]]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (OUT / f"{name}.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote", len(NB), "notebooks")

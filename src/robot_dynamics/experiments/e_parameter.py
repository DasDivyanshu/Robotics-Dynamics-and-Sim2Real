"""E01-E06, E08, E11, E12: deterministic parameter-uncertainty and controller experiments."""
from __future__ import annotations
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ..analysis.metrics import settling_time, overshoot
from ..analysis.energy_analysis import relative_energy_drift
from ..simulation import Plant, simulate, StepDisturbance, SinusoidalDisturbance
from ..uncertainty import apply_relative
from . import defaults as D
from .common import run_case

KEYS = ("rmse", "max_abs_error", "ee_rmse", "peak_tau", "sat_fraction", "J_tau")


def _row(meta, m):
    return {**meta, **{k: m[k] for k in KEYS}}


def e01_baseline(cfg, prof, ctx):
    dur, ref = prof["duration"], D.reference("sine")
    rows, res_ct = [], None
    for c in ("pid", "computed_torque", "adaptive"):
        res, m = run_case(D.NOMINAL, c, ref, dur)
        rows.append(_row({"controller": c}, m) | {"energy_balance_residual_max": m["energy_balance_residual_max"]})
        if c == "computed_torque":
            res_ct = res
    ctx.table("matched_metrics", pd.DataFrame(rows))
    res_ct.to_dataframe().to_csv(ctx.outdir / "datasets" / "E01_timeseries_computed_torque.csv", index=False, float_format="%.8g")
    # unforced, frictionless motion: energy conservation of the simulator itself
    free = []
    for meth in ("euler", "semi_implicit", "rk4"):
        r = simulate(Plant(D.NOMINAL.with_changes(b1=0, b2=0)), None, None, [0.5, 0.8, 0, 0], prof["free_duration"], D.DT, meth)
        free.append({"method": meth, "dt": D.DT, "relative_energy_drift": relative_energy_drift(r)})
    pas = simulate(Plant(D.NOMINAL), None, None, [0.5, 0.8, 1.0, -1.0], prof["free_duration"], D.DT, "rk4")
    ctx.table("free_motion_energy", pd.DataFrame(free))
    ctx.summary.update({"energy_lost_to_friction_J": float(pas.work_friction[-1]),
                        "energy_change_free_friction_J": float(pas.energy[-1] - pas.energy[0])})
    fig, ax = plt.subplots(2, 2, figsize=(10, 6))
    ax[0, 0].plot(res_ct.t, res_ct.q_ref[:, 0], "k--", label="ref"); ax[0, 0].plot(res_ct.t, res_ct.q[:, 0], label="q1")
    ax[0, 0].plot(res_ct.t, res_ct.q_ref[:, 1], "k--"); ax[0, 0].plot(res_ct.t, res_ct.q[:, 1], label="q2")
    ax[0, 0].set_title("Computed torque, matched model: joints"); ax[0, 0].legend(); ax[0, 0].set_ylabel("rad")
    ax[0, 1].plot(res_ct.t, res_ct.tau_applied); ax[0, 1].set_title("Applied torque"); ax[0, 1].set_ylabel("N m")
    ax[1, 0].plot(res_ct.t, res_ct.kinetic, label="T"); ax[1, 0].plot(res_ct.t, res_ct.potential, label="V")
    ax[1, 0].plot(res_ct.t, res_ct.energy, label="E=T+V"); ax[1, 0].legend(); ax[1, 0].set_title("Energies"); ax[1, 0].set_ylabel("J")
    ax[1, 1].semilogy(res_ct.t, np.abs(res_ct.energy_balance_residual) + 1e-16)
    ax[1, 1].set_title("|energy balance residual|"); ax[1, 1].set_ylabel("J")
    for a in ax.ravel(): a.set_xlabel("t [s]"); a.grid(alpha=.3)
    ctx.figure("baseline", fig)


def _sweep(ctx, cfg, prof, groups, label, controllers=("pid", "computed_torque"), coulomb_key=None):
    rows = []
    ref = D.reference(prof.get("reference", "sine"))
    for gname, names in groups.items():
        for d in prof["deltas"]:
            try:
                p = apply_relative(D.NOMINAL, {n: d for n in names})
            except Exception as exc:        # invalid physical parameter set: record, do not hide
                rows.append({"group": gname, "delta": d, "controller": "-", "status": f"invalid: {exc}"}); continue
            for c in controllers:
                _, m = run_case(p, c, ref, prof["duration"])
                rows.append(_row({"group": gname, "delta": d, "controller": c, "status": "ok"}, m))
    df = pd.DataFrame(rows)
    ctx.table("sweep", df)
    ok = df[df.status == "ok"]
    fig, axs = plt.subplots(1, len(controllers), figsize=(5.2 * len(controllers), 4), sharey=True)
    for ax, c in zip(np.atleast_1d(axs), controllers):
        for g, sub in ok[ok.controller == c].groupby("group", sort=False):
            ax.plot(sub.delta * 100, sub.rmse, "o-", label=g)
        ax.set_title(c); ax.set_xlabel(f"relative deviation of {label} [%]"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    np.atleast_1d(axs)[0].set_ylabel("joint-space RMSE [rad]")
    ctx.figure("rmse_vs_deviation", fig)
    return df


def e02_mass(cfg, prof, ctx):
    df = _sweep(ctx, cfg, prof, {"m1": ["m1"], "m2": ["m2"], "m1+m2": ["m1", "m2"]}, "mass")
    ctx.summary["rmse_at_matched"] = df[(df.delta == 0)].groupby("controller").rmse.mean().to_dict()


def e03_inertia(cfg, prof, ctx):
    _sweep(ctx, cfg, prof, {"I1": ["I1"], "I2": ["I2"], "I1+I2": ["I1", "I2"]}, "inertia (about COM)")
    # COM location (inertia about COM held fixed)
    rows = []
    ref = D.reference("sine")
    for d in prof["com_deltas"]:
        p = apply_relative(D.NOMINAL, {"c1": d, "c2": d})
        for c in ("pid", "computed_torque"):
            _, m = run_case(p, c, ref, prof["duration"])
            rows.append(_row({"group": "com c1+c2", "delta": d, "controller": c}, m))
    cdf = pd.DataFrame(rows); ctx.table("com_sweep", cdf)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for c, sub in cdf.groupby("controller"): ax.plot(sub.delta * 100, sub.rmse, "o-", label=c)
    ax.set_xlabel("COM distance deviation [%]"); ax.set_ylabel("RMSE [rad]"); ax.legend(); ax.grid(alpha=.3)
    ctx.figure("com_sweep", fig)


def e04_friction(cfg, prof, ctx):
    _sweep(ctx, cfg, prof, {"viscous b1+b2": ["b1", "b2"]}, "viscous friction")
    rows = []
    ref = D.reference("sine")
    for fc in prof["coulomb"]:
        for c in ("pid", "computed_torque"):
            _, m = run_case(D.NOMINAL, c, ref, prof["duration"], coulomb=[fc, fc])
            rows.append(_row({"model": "viscous nominal + Coulomb(tanh) in plant", "coulomb_Nm": fc, "controller": c}, m))
    cdf = pd.DataFrame(rows); ctx.table("coulomb", cdf)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for c, sub in cdf.groupby("controller"): ax.plot(sub.coulomb_Nm, sub.rmse, "o-", label=c)
    ax.set_xlabel("unmodelled Coulomb friction magnitude [N m]"); ax.set_ylabel("RMSE [rad]"); ax.legend(); ax.grid(alpha=.3)
    ctx.figure("coulomb", fig)


def e05_combined(cfg, prof, ctx):
    """2^3 factorial with levels {nominal, +delta}. (A first version used symmetric -/+ levels; because RMSE is
    V-shaped in the mismatch, signed main effects cancelled, so the design was changed - see interpretation.)"""
    A, B, C = prof["mass"], prof["inertia"], prof["friction"]
    ref = D.reference("sine"); rows = []
    for (a, b, c) in itertools.product((0, 1), repeat=3):
        p = apply_relative(D.NOMINAL, {"m1": a * A, "m2": a * A, "I1": b * B, "I2": b * B, "b1": c * C, "b2": c * C})
        for ctl in ("pid", "computed_torque"):
            _, m = run_case(p, ctl, ref, prof["duration"])
            rows.append(_row({"mass": a, "inertia": b, "friction": c, "controller": ctl}, m))
    df = pd.DataFrame(rows); ctx.table("factorial_runs", df)
    eff = []
    for ctl, sub in df.groupby("controller"):
        y = sub.rmse.values; X = 2 * sub[["mass", "inertia", "friction"]].values - 1   # contrasts -1/+1
        terms = {"mass": X[:, 0], "inertia": X[:, 1], "friction": X[:, 2], "mass*inertia": X[:, 0] * X[:, 1],
                 "mass*friction": X[:, 0] * X[:, 2], "inertia*friction": X[:, 1] * X[:, 2]}
        for k, v in terms.items():
            eff.append({"controller": ctl, "effect": k, "effect_on_rmse": float(2 * np.mean(y * v))})  # mean(high)-mean(low)
    edf = pd.DataFrame(eff); ctx.table("factorial_effects", edf)
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.38; names = list(edf.effect.unique())
    for i, (ctl, sub) in enumerate(edf.groupby("controller")):
        ax.bar(np.arange(len(names)) + i * w, sub.set_index("effect").loc[names].effect_on_rmse, w, label=ctl)
    ax.set_xticks(np.arange(len(names)) + w / 2); ax.set_xticklabels(names, rotation=20); ax.legend()
    ax.set_ylabel("factorial effect on RMSE [rad]"); ax.grid(alpha=.3, axis="y")
    ctx.figure("effects", fig)
    ctx.summary["levels"] = {"mass": A, "inertia": B, "friction": C, "design": "nominal vs +delta"}


def e06_pid_vs_ct(cfg, prof, ctx):
    ref = D.reference("sine"); rows = []
    for s in prof["levels"]:
        p = D.mismatch(D.NOMINAL, s)
        for c in ("pid", "computed_torque"):
            _, m = run_case(p, c, ref, prof["duration"])
            rows.append(_row({"mismatch": s, "controller": c}, m))
    df = pd.DataFrame(rows); ctx.table("mismatch_sweep", df)
    pv = df.pivot(index="mismatch", columns="controller", values="rmse")
    diff = (pv.computed_torque - pv.pid).values; s = pv.index.values
    cross = [float(s[i] - diff[i] * (s[i + 1] - s[i]) / (diff[i + 1] - diff[i])) for i in range(len(s) - 1) if diff[i] * diff[i + 1] < 0]
    ctx.summary["rmse_crossings_between_pid_and_ct"] = cross
    ctx.summary["ct_to_pid_rmse_ratio"] = {f"{k:+.2f}": float(v) for k, v in (pv.computed_torque / pv.pid).items()}
    fig, ax = plt.subplots(figsize=(6, 4))
    for c in pv.columns: ax.semilogy(pv.index * 100, pv[c], "o-", label=c)
    ax.set_xlabel("combined mismatch of m, I, b [%]"); ax.set_ylabel("RMSE [rad]"); ax.legend(); ax.grid(alpha=.3, which="both")
    ctx.figure("degradation", fig)


def e08_trajectories(cfg, prof, ctx):
    plant = apply_relative(D.NOMINAL, {"m1": .2, "m2": .2, "I1": .2, "I2": .2, "b1": .5, "b2": .5})
    rows = []
    for name in prof["trajectories"]:
        ref = D.reference(name)
        tt = np.arange(0, prof["duration"], 0.002); R = [ref(t) for t in tt]
        pk_v = float(np.max(np.abs([r[1] for r in R]))); pk_a = float(np.max(np.abs([r[2] for r in R])))
        for c in ("pid", "computed_torque", "adaptive"):
            _, m = run_case(plant, c, ref, prof["duration"])
            rows.append(_row({"trajectory": name, "ref_peak_qd": pk_v, "ref_peak_qdd": pk_a, "controller": c}, m))
    df = pd.DataFrame(rows); ctx.table("trajectory_suite", df)
    fig, ax = plt.subplots(figsize=(9, 4)); w = 0.27; names = list(df.trajectory.unique())
    for i, (c, sub) in enumerate(df.groupby("controller", sort=False)):
        ax.bar(np.arange(len(names)) + i * w, sub.set_index("trajectory").loc[names].rmse, w, label=c)
    ax.set_xticks(np.arange(len(names)) + w); ax.set_xticklabels(names); ax.set_yscale("log"); ax.legend()
    ax.set_ylabel("RMSE [rad]"); ax.set_title("Fixed mismatch: m,I +20%, b +50%"); ax.grid(alpha=.3, axis="y")
    ctx.figure("trajectory_comparison", fig)


def e11_disturbance(cfg, prof, ctx):
    ref = D.reference("p2p"); t_on = prof["t_on"]; rows = []
    cases = {"step": StepDisturbance(prof["amp"], t_on), "sinusoid_1Hz": SinusoidalDisturbance(prof["amp"], 1.0, t_on)}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ci, (dname, dist) in enumerate(cases.items()):
        for c in ("pid", "computed_torque", "adaptive"):
            res, m = run_case(D.NOMINAL, c, ref, prof["duration"], disturbance=dist)
            e = np.abs(res.error); after = res.t >= t_on
            rows.append({"disturbance": dname, "controller": c, "max_error_after_onset": float(e[after].max()),
                         "settling_time_s": settling_time(res.t, res.error, prof["band"], 0.5, t_on),
                         "rmse": m["rmse"], "peak_tau": m["peak_tau"]})
            axs[ci].plot(res.t, np.linalg.norm(res.error, axis=1), label=c)
        axs[ci].set_yscale("log"); axs[ci].axvline(t_on, color="k", ls=":"); axs[ci].set_title(dname)
        axs[ci].set_xlabel("t [s]"); axs[ci].set_ylabel("|e| [rad]"); axs[ci].legend(); axs[ci].grid(alpha=.3, which="both")
    ctx.table("disturbance", pd.DataFrame(rows)); ctx.figure("error_traces", fig)
    ctx.summary["settling_band_rad"] = prof["band"]


def e12_saturation(cfg, prof, ctx):
    ref = D.reference("p2p_fast"); rows = []
    q0, q1 = ref(0)[0], ref(10)[0]
    for lim in prof["limits"]:
        for c in ("pid", "pid_no_aw", "computed_torque"):
            res, m = run_case(D.NOMINAL, c, ref, prof["duration"], tau_limit=[lim, lim])
            rows.append({"limit_Nm": lim, "controller": c, "rmse": m["rmse"], "max_abs_error": m["max_abs_error"],
                         "sat_fraction": m["sat_fraction"], "sat_duration_s": m["sat_duration"],
                         "overshoot_j1": overshoot(res.q[:, 0], q0[0], q1[0]),
                         "final_error": float(np.max(np.abs(res.error[-1]))),
                         "settling_time_s": settling_time(res.t, res.error, 0.01, 0.5, 0.0)})
    df = pd.DataFrame(rows); ctx.table("saturation", df)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for c, sub in df.groupby("controller", sort=False):
        axs[0].semilogy(sub.limit_Nm, sub.rmse, "o-", label=c); axs[1].plot(sub.limit_Nm, sub.sat_fraction, "o-", label=c)
    axs[0].set_ylabel("RMSE [rad]"); axs[1].set_ylabel("saturation fraction")
    for a in axs: a.set_xlabel("torque limit [N m]"); a.grid(alpha=.3, which="both"); a.legend()
    ctx.figure("saturation", fig)

"""E09 numerical convergence, E10 numerical stability."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ..analysis.convergence import observed_order
from ..analysis.energy_analysis import relative_energy_drift
from ..analysis.metrics import tracking_metrics
from ..control import ComputedTorqueController
from ..simulation import Plant, simulate, simulate_free_scipy
from . import defaults as D

NOF = D.NOMINAL.with_changes(b1=0.0, b2=0.0)
X0 = [0.5, 0.8, 0.0, 0.0]


def e09_convergence(cfg, prof, ctx):
    T, hs = prof["duration"], prof["dts"]
    n_ref = int(round(T / hs[0])) + 1
    ref = simulate_free_scipy(Plant(NOF), X0, T, "DOP853", rtol=1e-13, atol=1e-14, n_samples=n_ref)  # numerical reference
    rows = []
    for method in ("euler", "semi_implicit", "rk4"):
        for h in hs:
            stride = int(round(hs[0] / h)); t0 = time.perf_counter()
            r = simulate(Plant(NOF), None, None, X0, T, h, method)
            wall = time.perf_counter() - t0
            err = float(np.max(np.linalg.norm(r.q[::stride] - ref.q, axis=1)))
            rows.append({"method": method, "dt_or_tol": h, "max_q_error": err, "rel_energy_drift": relative_energy_drift(r),
                         "wall_time_s": wall, "n_steps_or_nfev": int(round(T / h)),
                         "n_rhs_evals": int(round(T / h)) * (4 if method == "rk4" else 1)})
    for method in ("RK45", "DOP853"):
        for tol in prof["tols"]:
            t0 = time.perf_counter()
            r = simulate_free_scipy(Plant(NOF), X0, T, method, rtol=tol, atol=tol * 1e-2, n_samples=n_ref)
            wall = time.perf_counter() - t0
            rows.append({"method": method, "dt_or_tol": tol, "max_q_error": float(np.max(np.linalg.norm(r.q - ref.q, axis=1))),
                         "rel_energy_drift": relative_energy_drift(r), "wall_time_s": wall, "n_steps_or_nfev": r.metadata["nfev"],
                         "n_rhs_evals": r.metadata["nfev"]})
    df = pd.DataFrame(rows); ctx.table("convergence", df)
    orders = {m: observed_order(g.dt_or_tol.values[-3:], g.max_q_error.values[-3:]) for m, g in df[df.method.isin(["euler", "semi_implicit", "rk4"])].groupby("method")}
    ctx.summary["observed_order_last_three_dts"] = orders
    ctx.summary["reference"] = "DOP853 rtol=1e-13, atol=1e-14 (itself numerical, not exact truth)"
    ctx.summary["cost_note"] = "n_rhs_evals (right-hand-side evaluations) is the hardware-independent cost measure; wall time includes per-sample output post-processing and is biased against fixed-step runs"
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for m, g in df.groupby("method", sort=False):
        axs[0].loglog(g.dt_or_tol, g.max_q_error, "o-", label=m)
        axs[1].loglog(g.dt_or_tol, np.maximum(g.rel_energy_drift, 1e-17), "o-", label=m)
        axs[2].loglog(g.n_rhs_evals, g.max_q_error, "o-", label=m)
    axs[0].set_xlabel("dt (fixed-step) or rtol (SciPy)"); axs[0].set_ylabel("max |q - q_ref| [rad]")
    axs[1].set_xlabel("dt or rtol"); axs[1].set_ylabel("relative energy drift"); axs[2].set_xlabel("right-hand-side evaluations"); axs[2].set_ylabel("max |q - q_ref| [rad]")
    for a in axs: a.grid(alpha=.3, which="both"); a.legend(fontsize=7)
    ctx.figure("convergence", fig)


def e10_stability(cfg, prof, ctx):
    rows = []
    for method in ("euler", "semi_implicit", "rk4"):
        for h in prof["dts"]:
            r = simulate(Plant(NOF), None, None, X0, prof["duration"], h, method, on_divergence="truncate")
            rows.append({"method": method, "dt": h, "diverged": r.metadata["diverged"], "t_end_reached": float(r.t[-1]),
                         "rel_energy_drift": relative_energy_drift(r), "max_energy_ratio": float(np.max(np.abs(r.energy)) / abs(r.energy[0]))})
    df = pd.DataFrame(rows); ctx.table("energy_drift", df)
    ref = D.reference("sine"); grid = []
    for method in ("euler", "rk4"):
        for w in prof["omegas"]:
            for h in prof["gain_dts"]:
                ctl = ComputedTorqueController(D.NOMINAL, [w**2] * 2, [2 * w] * 2)
                x0 = np.r_[ref(0)[0], ref(0)[1]]
                r = simulate(Plant(D.NOMINAL, tau_limit=None), ctl, ref, x0, 1.0, h, method, on_divergence="truncate")
                e = np.nan if r.metadata["diverged"] else tracking_metrics(r)["rmse"]
                status = "diverged" if r.metadata["diverged"] else ("unstable/poor" if e > 0.1 else "ok")
                grid.append({"method": method, "omega_n": w, "dt": h, "omega_dt": w * h, "rmse": e, "status": status})
    gdf = pd.DataFrame(grid); ctx.table("gain_vs_dt", gdf)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for m, g in df.groupby("method", sort=False):
        axs[0].loglog(g.dt, np.maximum(g.rel_energy_drift, 1e-17), "o-", label=m)
    axs[0].set_xlabel("dt [s]"); axs[0].set_ylabel("relative energy drift"); axs[0].legend(); axs[0].grid(alpha=.3, which="both")
    cmap = {"ok": 0, "unstable/poor": 1, "diverged": 2}
    for ax, m in zip(axs[1:], ("euler", "rk4")):
        sub = gdf[gdf.method == m]
        Z = np.array([[cmap[sub[(sub.omega_n == w) & (sub.dt == h)].status.iloc[0]] for h in prof["gain_dts"]] for w in prof["omegas"]])
        ax.imshow(Z, cmap="RdYlGn_r", vmin=0, vmax=2, aspect="auto")
        ax.set_xticks(range(len(prof["gain_dts"]))); ax.set_xticklabels(prof["gain_dts"]); ax.set_yticks(range(len(prof["omegas"]))); ax.set_yticklabels(prof["omegas"])
        ax.set_xlabel("dt [s]"); ax.set_ylabel("CT natural frequency [rad/s]"); ax.set_title(f"{m}: green ok / yellow poor / red diverged")
    ctx.figure("stability", fig)

"""E07 adaptive control, E15 parameter identifiability, E18 adaptive excitation."""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ..control.adaptive import params_to_theta, regressor, THETA_NAMES
from . import defaults as D
from .common import run_case


def _late_rmse(res, frac=0.5):
    m = res.t >= frac * res.t[-1]
    return float(np.sqrt(np.mean(res.error[m] ** 2)))


def e07_adaptive(cfg, prof, ctx):
    ref = D.reference("sine"); rows = []; traces = {}
    for s in prof["levels"]:
        plant = D.mismatch(D.NOMINAL, s); th = params_to_theta(plant)
        for c in ("pid", "computed_torque", "adaptive_frozen", "adaptive"):
            res, m = run_case(plant, c, ref, prof["duration"])
            row = {"mismatch": s, "controller": c, "rmse": m["rmse"], "rmse_late_half": _late_rmse(res),
                   "max_abs_error": m["max_abs_error"], "peak_tau": m["peak_tau"], "sat_fraction": m["sat_fraction"]}
            if c == "adaptive":
                rel = np.abs(res.controller_state["theta_hat"][-1] - th) / th
                row.update({f"final_rel_err_{n}": float(v) for n, v in zip(THETA_NAMES, rel)})
                row["initial_rel_err_mean"] = float(np.mean(np.abs(params_to_theta(D.NOMINAL) - th) / th))
                row["final_rel_err_mean"] = float(rel.mean())
                traces[s] = (res.t, res.controller_state["theta_hat"] / th)
            rows.append(row)
    df = pd.DataFrame(rows); ctx.table("adaptive_comparison", df)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for c, sub in df.groupby("controller", sort=False):
        axs[0].semilogy(sub.mismatch * 100, sub.rmse_late_half, "o-", label=c)
    axs[0].set_xlabel("combined mismatch [%]"); axs[0].set_ylabel("RMSE, 2nd half of run [rad]"); axs[0].legend(); axs[0].grid(alpha=.3, which="both")
    s_show = max(traces)
    t, tr = traces[s_show]
    for j, n in enumerate(THETA_NAMES): axs[1].plot(t, tr[:, j], label=n)
    axs[1].axhline(1, color="k", ls=":"); axs[1].set_title(f"theta_hat / theta_true at mismatch {s_show:+.0%}")
    axs[1].set_xlabel("t [s]"); axs[1].legend(fontsize=7, ncol=2); axs[1].grid(alpha=.3)
    ctx.figure("adaptive", fig)


def _trajectory_stack(ref, duration, dt=0.01):
    Ys = []
    for t in np.arange(0, duration, dt):
        q, qd, qdd = ref(t); Ys.append(regressor(q, qd, qd, qdd))
    return np.vstack(Ys)


def e15_identifiability(cfg, prof, ctx):
    th = params_to_theta(D.NOMINAL); rng = np.random.default_rng(ctx.seed)
    rows, svs = [], {}
    for name in prof["trajectories"]:
        ref = D.reference(name); Y = _trajectory_stack(ref, prof["duration"])
        sv = np.linalg.svd(Y * th, compute_uv=False)     # columns scaled by true theta: comparable units
        svs[name] = sv
        rank = int(np.sum(sv > 1e-6 * sv[0]))
        # closed-loop data (computed torque on the true model), torque noise, least squares
        res, _ = run_case(D.NOMINAL, "computed_torque", ref, prof["duration"])
        Yd = np.vstack([regressor(res.q[k], res.qd[k], res.qd[k], res.qdd[k]) for k in range(len(res.t) - 1)])
        tau = res.tau_applied[:-1].reshape(-1)
        rel_errs = []
        for _ in range(prof["n_noise"]):
            noisy = tau + rng.normal(0, prof["noise_rel"] * np.sqrt(np.mean(tau**2)), tau.shape)
            est = np.linalg.lstsq(Yd, noisy, rcond=None)[0]
            rel_errs.append(np.abs(est - th) / th)
        med = np.median(rel_errs, axis=0)
        row = {"trajectory": name, "numerical_rank_of_7": rank, "cond_scaled_regressor": float(sv[0] / sv[-1]) if sv[-1] > 1e-9 * sv[0] else float("inf")}
        row.update({f"median_rel_err_{n}": float(v) for n, v in zip(THETA_NAMES, med)})
        rows.append(row)
    df = pd.DataFrame(rows); ctx.table("identifiability", df)
    ctx.table("singular_values", pd.DataFrame({k: v for k, v in svs.items()}))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for k, v in svs.items(): axs[0].semilogy(range(1, 8), np.maximum(v, 1e-18), "o-", label=k)
    axs[0].set_xlabel("singular value index"); axs[0].set_ylabel("scaled regressor singular values"); axs[0].legend(fontsize=7); axs[0].grid(alpha=.3, which="both")
    errcols = [f"median_rel_err_{n}" for n in THETA_NAMES]
    im = axs[1].imshow(np.log10(np.maximum(df[errcols].values, 1e-12)), aspect="auto", cmap="viridis")
    axs[1].set_xticks(range(7)); axs[1].set_xticklabels(THETA_NAMES, rotation=30); axs[1].set_yticks(range(len(df))); axs[1].set_yticklabels(df.trajectory)
    plt.colorbar(im, ax=axs[1], label="log10 median relative error"); axs[1].set_title("LS identification error")
    ctx.figure("identifiability", fig)
    ctx.summary["noise_model"] = f"i.i.d. Gaussian on measured torque, sigma = {prof['noise_rel']} x rms(tau); q, qd, qdd noise-free"


def e18_excitation(cfg, prof, ctx):
    s = prof["mismatch"]; plant = D.mismatch(D.NOMINAL, s); th = params_to_theta(plant); rows = []
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for name in prof["references"]:
        ref = D.reference(name) if name != "hold" else (lambda t: (np.array([0.5, 0.8]), np.zeros(2), np.zeros(2)))
        res, m = run_case(plant, "adaptive", ref, prof["duration"])
        thh = res.controller_state["theta_hat"]
        late = res.t >= 0.5 * res.t[-1]
        Y = np.vstack([regressor(res.q[k], res.qd[k], res.qd[k], res.qdd[k]) for k in np.where(late)[0]])
        sv = np.linalg.svd(Y * th, compute_uv=False)
        rel = np.abs(thh[-1] - th) / th
        row = {"reference": name, "rmse_late_half": _late_rmse(res), "final_theta_rel_err_mean": float(rel.mean()),
               "final_theta_rel_err_max": float(rel.max()), "cond_scaled_regressor_late": float(sv[0] / sv[-1]) if sv[-1] > 1e-9 * sv[0] else float("inf")}
        row.update({f"final_rel_err_{n}": float(v) for n, v in zip(THETA_NAMES, rel)})
        rows.append(row)
        axs[0].semilogy(res.t, np.linalg.norm(res.error, axis=1) + 1e-12, label=name)
        axs[1].semilogy(res.t, np.linalg.norm((thh - th) / th, axis=1), label=name)
    axs[0].set_ylabel("|e| [rad]"); axs[1].set_ylabel("||(theta_hat - theta)/theta||")
    for a in axs: a.set_xlabel("t [s]"); a.legend(); a.grid(alpha=.3, which="both")
    ctx.table("excitation", pd.DataFrame(rows)); ctx.figure("excitation", fig)

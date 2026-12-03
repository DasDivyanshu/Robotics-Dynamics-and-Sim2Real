"""E13 sensitivity ranking, E14 Monte Carlo uncertainty analysis."""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ..analysis.statistics import summarize
from ..uncertainty import (RandomUncertainty, UNCERTAIN_PARAMETERS, sample_parameters, local_sensitivity,
                           rank_sensitivity, monte_carlo)
from . import defaults as D
from .common import run_case

SPREAD = {"m1": 0.10, "m2": 0.10, "c1": 0.05, "c2": 0.05, "I1": 0.10, "I2": 0.10, "b1": 0.30, "b2": 0.30}


def _rmse_fn(ctl, dur, ref):
    return lambda p: run_case(p, ctl, ref, dur)[1]["rmse"]


def e13_sensitivity(cfg, prof, ctx):
    ref = D.reference("sine"); rows = []
    names = list(UNCERTAIN_PARAMETERS)
    spec = RandomUncertainty(SPREAD, "truncnormal", 2.0)
    params, deltas, info = sample_parameters(D.NOMINAL, spec, prof["n_samples"], ctx.seed)
    glob = {}
    for c in ("pid", "computed_torque"):
        loc = local_sensitivity(_rmse_fn(c, prof["duration"], ref), D.NOMINAL, names, prof["rel_step"])
        res = monte_carlo(lambda p: {"rmse": run_case(p, c, ref, prof["duration"])[1]["rmse"]}, params, f"E13-{c}", ctx.progress)
        y = np.array([r.get("rmse", np.nan) for r in res])
        glob[c] = rank_sensitivity(list(spec.spread), deltas, y)
        for n in names:
            rows.append({"controller": c, "parameter": n, "local_mean_abs_slope_rad_per_unit_rel": loc[n]["mean_abs_slope"],
                         "local_plus": loc[n]["plus"], "local_minus": loc[n]["minus"],
                         "global_spearman_abs": glob[c][n]["spearman_abs"], "global_spearman_signed": glob[c][n]["spearman_signed"]})
    df = pd.DataFrame(rows); ctx.table("sensitivity", df)
    ctx.summary["ranking_local"] = {c: g.sort_values("local_mean_abs_slope_rad_per_unit_rel", ascending=False).parameter.tolist()
                                    for c, g in df.groupby("controller")}
    ctx.summary["sampling"] = {"n": prof["n_samples"], "spread": SPREAD, "rejected": info["rejected"], "seed": ctx.seed}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4)); w = 0.38
    for i, (c, g) in enumerate(df.groupby("controller")):
        g = g.set_index("parameter").loc[names]
        axs[0].bar(np.arange(len(names)) + i * w, g.local_mean_abs_slope_rad_per_unit_rel, w, label=c)
        axs[1].bar(np.arange(len(names)) + i * w, g.global_spearman_abs, w, label=c)
    for a, t in zip(axs, ("Local: mean |dRMSE/d(rel. change)| [rad]", "Global: Spearman(|delta|, RMSE)")):
        a.set_xticks(np.arange(len(names)) + w / 2); a.set_xticklabels(names); a.set_title(t); a.legend(); a.grid(alpha=.3, axis="y")
    ctx.figure("sensitivity", fig)


def e14_monte_carlo(cfg, prof, ctx):
    ref = D.reference("sine"); n = prof["n_samples"]
    variants = {"independent": RandomUncertainty(SPREAD, "truncnormal", 2.0),
                "mass_inertia_coupled": RandomUncertainty({k: v for k, v in SPREAD.items() if k not in ("I1", "I2")},
                                                         "truncnormal", 2.0, couple_inertia=True)}
    long_rows, stats_rows, fig_data = [], [], {}
    for vi, (vname, spec) in enumerate(variants.items()):
        params, deltas, info = sample_parameters(D.NOMINAL, spec, n, ctx.seed + vi)
        ctx.summary[f"sampling_{vname}"] = {"n": n, "seed": ctx.seed + vi, "rejected": info["rejected"], "spread": spec.spread}
        for c in ("pid", "computed_torque", "adaptive"):
            def fn(p, c=c):
                _, m = run_case(p, c, ref, prof["duration"]); return {k: m[k] for k in ("rmse", "max_abs_error", "peak_tau", "sat_fraction")}
            res = monte_carlo(fn, params, f"E14-{vname}-{c}", ctx.progress)
            for i, r in enumerate(res):
                long_rows.append({"variant": vname, "controller": c, "sample": i, **{k: r.get(k, np.nan) for k in ("rmse", "max_abs_error", "peak_tau", "sat_fraction")},
                                  "diverged": r["diverged"], **{f"delta_{k}": v for k, v in zip(info["names"], deltas[i])}})
            rm = np.array([r.get("rmse", np.nan) for r in res])
            fig_data[(vname, c)] = rm
            for metric in ("rmse", "max_abs_error"):
                arr = np.array([r.get(metric, np.nan) for r in res])
                stats_rows.append({"variant": vname, "controller": c, "metric": metric, **summarize(arr), "n_diverged": int(sum(r["diverged"] for r in res))})
    ctx.table("samples", pd.DataFrame(long_rows)); ctx.table("statistics", pd.DataFrame(stats_rows))
    fig, axs = plt.subplots(1, len(variants), figsize=(6 * len(variants), 4), sharey=True)
    for ax, vname in zip(np.atleast_1d(axs), variants):
        bins = np.linspace(-4, 0, 25)
        for c in ("pid", "computed_torque", "adaptive"):
            ax.hist(np.log10(fig_data[(vname, c)]), bins=bins, alpha=.55, label=c)
        ax.set_title(vname); ax.set_xlabel("log10 RMSE [rad]"); ax.legend(); ax.grid(alpha=.3)
    np.atleast_1d(axs)[0].set_ylabel("count")
    ctx.figure("rmse_histograms", fig)

"""E16 Jacobian singularities."""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ..kinematics import jacobian
from ..trajectories import cartesian_line
from . import defaults as D
from .common import run_case

L1, L2 = D.L1, D.L2


def e16_singularities(cfg, prof, ctx):
    q2 = np.linspace(0.01, np.pi - 0.01, 200); rows = []
    for v in q2:
        J = jacobian([0.3, v], L1, L2); s = np.linalg.svd(J, compute_uv=False)
        rows.append({"q2": v, "det_J": abs(np.linalg.det(J)), "sigma_min": s[-1], "sigma_max": s[0], "cond_J": s[0] / s[-1],
                     "analytic_det": L1 * L2 * np.sin(v)})
    sdf = pd.DataFrame(rows); ctx.table("jacobian_sweep", sdf)
    ctx.summary["max_abs_det_error_vs_l1l2sinq2"] = float(np.max(np.abs(sdf.det_J - sdf.analytic_det)))
    p0 = np.array([0.3 * np.cos(0.5), 0.3 * np.sin(0.5)]); out = []
    for frac in prof["r_end_fractions"]:
        r_end = frac * (L1 + L2); p1 = np.array([r_end * np.cos(0.5), r_end * np.sin(0.5)])
        ref = cartesian_line(p0, p1, prof["move_time"], L1, L2, "up", singularity_tol=1e-6)
        tt = np.arange(0, prof["move_time"] + 0.2, 0.002); R = [ref(t) for t in tt]
        pk_v = float(np.max(np.abs([r[1] for r in R]))); pk_a = float(np.max(np.abs([r[2] for r in R])))
        _, m = run_case(D.NOMINAL, "computed_torque", ref, prof["move_time"] + 0.2)
        out.append({"r_end_over_reach": frac, "ref_peak_qd_rad_s": pk_v, "ref_peak_qdd_rad_s2": pk_a,
                    "ee_rmse_m": m["ee_rmse"], "ee_max_error_m": m["ee_max_error"], "peak_tau": m["peak_tau"],
                    "sat_fraction": m["sat_fraction"]})
    odf = pd.DataFrame(out); ctx.table("approach_to_boundary", odf)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    axs[0].semilogy(sdf.q2, sdf.cond_J, label="cond(J)"); axs[0].set_xlabel("q2 [rad]"); axs[0].set_ylabel("cond(J)")
    ax2 = axs[0].twinx(); ax2.plot(sdf.q2, sdf.det_J, "r", label="|det J|"); ax2.set_ylabel("|det J| [m^2]", color="r")
    axs[1].plot(sdf.q2, sdf.sigma_min, label="sigma_min"); axs[1].plot(sdf.q2, sdf.sigma_max, label="sigma_max")
    axs[1].set_xlabel("q2 [rad]"); axs[1].set_ylabel("singular values of J [m/rad]"); axs[1].legend()
    axs[2].semilogy(odf.r_end_over_reach, odf.ref_peak_qd_rad_s, "o-", label="peak |qd_ref|")
    axs[2].semilogy(odf.r_end_over_reach, odf.ee_rmse_m, "s-", label="CT end-effector RMSE [m]")
    axs[2].set_xlabel("path end radius / (l1+l2)"); axs[2].legend()
    for a in axs: a.grid(alpha=.3, which="both")
    ctx.figure("singularities", fig)

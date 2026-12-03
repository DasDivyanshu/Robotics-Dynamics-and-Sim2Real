"""Shared experiment helpers and output context."""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..analysis.metrics import all_metrics
from ..parameters import ManipulatorParameters
from ..simulation import Plant, simulate
from . import defaults as D


class Context:
    """Collects tables, figures and summary values for one experiment run."""

    def __init__(self, exp_id: str, outdir: Path, profile: str, seed: int, progress: bool = True):
        self.exp_id, self.outdir, self.profile, self.seed, self.progress = exp_id, Path(outdir), profile, seed, progress
        self.tables: Dict[str, pd.DataFrame] = {}
        self.figures: list = []
        self.summary: dict = {}
        for sub in ("datasets", "figures", "summaries"):
            (self.outdir / sub).mkdir(parents=True, exist_ok=True)

    def log(self, msg: str):
        if self.progress:
            print(f"[{self.exp_id}] {msg}", file=sys.stderr, flush=True)

    def table(self, name: str, df: pd.DataFrame):
        self.tables[name] = df
        df.to_csv(self.outdir / "datasets" / f"{self.exp_id}_{name}.csv", index=False, float_format="%.8g")

    def figure(self, name: str, fig):
        path = self.outdir / "figures" / f"{self.exp_id}_{name}.png"
        fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
        self.figures.append(path.name)


def run_case(plant_params: ManipulatorParameters, controller: str, ref, duration: float, dt: float = D.DT,
             nominal: ManipulatorParameters = D.NOMINAL, tau_limit=D.TAU_LIMIT, coulomb=None, disturbance=None,
             method: str = "rk4", t_skip: float = 0.0, ctrl_kwargs: Optional[dict] = None, x0=None):
    """One closed-loop run. Controller uses ``nominal``; the plant uses ``plant_params``. Returns (result, metrics)."""
    ctl = D.make_controller(controller, nominal, tau_limit, **(ctrl_kwargs or {}))
    q0, qd0, _ = ref(0.0)
    x0 = np.r_[q0, qd0] if x0 is None else x0
    plant = Plant(plant_params, tau_limit=tau_limit, coulomb=coulomb, disturbance=disturbance)
    res = simulate(plant, ctl, ref, x0, duration, dt, method)
    return res, all_metrics(res, t_skip)


def rows_to_df(rows):
    return pd.DataFrame(rows)


def line_plot(ax, df, x, y, group, **kw):
    for key, g in df.groupby(group, sort=False):
        ax.plot(g[x], g[y], marker="o", label=str(key), **kw)
    ax.set_xlabel(x); ax.set_ylabel(y); ax.grid(alpha=.3); ax.legend(fontsize=7)

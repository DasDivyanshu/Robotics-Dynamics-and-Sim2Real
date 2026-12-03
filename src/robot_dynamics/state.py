"""Documented output data structure shared by the engine, analysis and notebooks.

Array shapes: ``t`` is (N,), all joint quantities are (N, 2) with columns
[joint 1, joint 2], energies/work are (N,).

Sign/time conventions
---------------------
* Torques are sampled-data (zero-order hold): ``tau_applied[k]`` acts on [t_k, t_k+1).
  The last sample repeats the previous torque (it is never applied).
* ``work_actuator[k]``  = integral_0^{t_k} tau_applied . qd dt  (signed; exact for ZOH torque)
* ``work_external[k]``  = integral of tau_ext . qd dt
* ``work_friction[k]``  = integral of F(qd) . qd dt >= 0 (dissipated; trapezoidal rule)
* Balance (constant parameters): E[k]-E[0] = work_actuator + work_external - work_friction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class SimulationResult:
    t: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray
    tau_cmd: np.ndarray
    tau_applied: np.ndarray
    tau_ext: np.ndarray
    saturated: np.ndarray
    q_ref: Optional[np.ndarray]
    qd_ref: Optional[np.ndarray]
    qdd_ref: Optional[np.ndarray]
    ee_pos: np.ndarray
    ee_vel: np.ndarray
    ee_pos_ref: Optional[np.ndarray]
    kinetic: np.ndarray
    potential: np.ndarray
    energy: np.ndarray
    work_actuator: np.ndarray
    work_external: np.ndarray
    work_friction: np.ndarray
    controller_state: Dict[str, np.ndarray] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def error(self) -> np.ndarray:
        """Joint tracking error q_ref - q (N, 2)."""
        if self.q_ref is None:
            raise ValueError("no reference trajectory was supplied")
        return self.q_ref - self.q

    @property
    def energy_balance_residual(self) -> np.ndarray:
        return (self.energy - self.energy[0]
                - (self.work_actuator + self.work_external - self.work_friction))

    def to_dataframe(self) -> pd.DataFrame:
        cols: Dict[str, np.ndarray] = {"t": self.t}
        for name in ("q", "qd", "qdd", "tau_cmd", "tau_applied", "tau_ext", "saturated",
                     "q_ref", "qd_ref", "qdd_ref", "ee_pos", "ee_vel", "ee_pos_ref"):
            a = getattr(self, name)
            if a is None:
                continue
            for j in range(a.shape[1]):
                suffix = ("x", "y")[j] if name.startswith("ee_") else ("1", "2")[j]
                cols[f"{name}_{suffix}"] = a[:, j].astype(float) if a.dtype == bool else a[:, j]
        for name in ("kinetic", "potential", "energy", "work_actuator", "work_external", "work_friction"):
            cols[name] = getattr(self, name)
        for key, arr in self.controller_state.items():
            arr = np.asarray(arr)
            if arr.ndim == 1:
                cols[f"ctrl_{key}"] = arr
            else:
                for j in range(arr.shape[1]):
                    cols[f"ctrl_{key}_{j}"] = arr[:, j]
        return pd.DataFrame(cols)

    def save_csv(self, path) -> None:
        self.to_dataframe().to_csv(path, index=False)

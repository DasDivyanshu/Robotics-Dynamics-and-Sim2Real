from __future__ import annotations
import numpy as np
from ..state import SimulationResult


def relative_energy_drift(res: SimulationResult) -> float:
    """max |E - E0| / max(|E0|, scale), scale = max kinetic+|potential range| to avoid division by ~0."""
    scale = max(abs(res.energy[0]), float(np.ptp(res.potential)) + float(np.max(res.kinetic)), 1e-12)
    return float(np.max(np.abs(res.energy - res.energy[0])) / scale)

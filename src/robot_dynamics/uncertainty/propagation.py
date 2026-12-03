"""Monte Carlo uncertainty propagation with a plain stderr progress indicator."""
from __future__ import annotations
import sys
import time
from typing import Callable, Dict, List, Sequence
from ..simulation.engine import SimulationDiverged


def monte_carlo(fn: Callable, samples: Sequence, label: str = "MC", progress: bool = True) -> List[Dict]:
    """Run ``fn(sample) -> dict`` for each sample. Divergence is recorded, never hidden."""
    out: List[Dict] = []
    t0 = time.time(); n = len(samples)
    for i, s in enumerate(samples):
        try:
            r = dict(fn(s)); r["diverged"] = False
        except SimulationDiverged as exc:
            r = {"diverged": True, "diverged_at": exc.t}
        out.append(r)
        if progress and (i + 1) % max(1, n // 10) == 0:
            print(f"[{label}] {i+1}/{n} ({time.time()-t0:.1f}s)", file=sys.stderr, flush=True)
    return out

"""Creates results/figures/arm_tracking.gif from a real closed-loop simulation (computed torque vs PID, +20% mismatch)."""
import os, sys
from pathlib import Path
os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from robot_dynamics.experiments import defaults as D
from robot_dynamics.experiments.common import run_case
from robot_dynamics.kinematics import link_positions
from robot_dynamics.visualization.plots import workspace_patch

ref = D.reference("sine")
plant = D.mismatch(D.NOMINAL, 0.2)
runs = {c: run_case(plant, c, ref, 3.0)[0] for c in ("pid", "computed_torque", "adaptive")}
colors = {"pid": "tab:orange", "computed_torque": "tab:blue", "adaptive": "tab:green"}
fig, ax = plt.subplots(figsize=(5.2, 5.2)); R = 1.1 * (D.L1 + D.L2)
ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_aspect("equal"); ax.grid(alpha=.3); workspace_patch(ax, D.L1, D.L2)
ref_path = runs["pid"].ee_pos_ref; ax.plot(ref_path[:, 0], ref_path[:, 1], "k--", lw=0.8, label="reference")
lines = {c: ax.plot([], [], "-o", color=colors[c], lw=2, ms=3, alpha=.8, label=c)[0] for c in runs}
ax.legend(loc="upper right", fontsize=7); ax.set_title("2R arm tracking with +20% model mismatch", fontsize=9)
txt = ax.text(0.02, 0.96, "", transform=ax.transAxes, va="top", fontsize=8)
frames = np.arange(0, 3001, 40)
def update(i):
    for c, r in runs.items():
        p = link_positions(r.q[i], D.L1, D.L2); lines[c].set_data(p[:, 0], p[:, 1])
    txt.set_text(f"t = {runs['pid'].t[i]:.2f} s"); return list(lines.values())
anim = FuncAnimation(fig, update, frames=frames, blit=False)
out = ROOT / "results" / "figures" / "arm_tracking.gif"; anim.save(out, writer=PillowWriter(fps=20), dpi=60)
print("wrote", out, out.stat().st_size // 1024, "KiB")

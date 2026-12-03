"""Matplotlib helpers. Everything drawn here comes from computed states (SimulationResult / kinematics)."""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Wedge

from ..kinematics.forward import link_positions
from ..state import SimulationResult


def in_notebook() -> bool:
    try:
        from IPython import get_ipython
        return get_ipython() is not None and "IPKernelApp" in get_ipython().config
    except Exception:
        return False


def workspace_patch(ax, l1: float, l2: float, alpha: float = 0.08):
    """Shade the annular reachable workspace |l1-l2| <= r <= l1+l2."""
    ax.add_patch(Wedge((0, 0), l1 + l2, 0, 360, width=(l1 + l2) - abs(l1 - l2), alpha=alpha, color="tab:blue"))
    ax.add_patch(Circle((0, 0), l1 + l2, fill=False, ls=":", lw=0.8, color="tab:blue"))
    if abs(l1 - l2) > 1e-9:
        ax.add_patch(Circle((0, 0), abs(l1 - l2), fill=False, ls=":", lw=0.8, color="tab:blue"))


def draw_arm(ax, q, l1: float, l2: float, color="k", alpha=1.0, lw=3, label=None):
    pts = link_positions(q, l1, l2)
    ax.plot(pts[:, 0], pts[:, 1], "-o", color=color, alpha=alpha, lw=lw, ms=5, label=label)
    ax.plot(pts[-1, 0], pts[-1, 1], "s", color="tab:red", alpha=alpha, ms=6)


def plot_tracking(res: SimulationResult, title: str = ""):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    for j in range(2):
        ax[0].plot(res.t, res.q[:, j], label=f"q{j+1}")
        if res.q_ref is not None:
            ax[0].plot(res.t, res.q_ref[:, j], "k--", lw=0.8)
    ax[0].set_ylabel("joint angle [rad]"); ax[0].legend(); ax[0].set_title(title)
    if res.q_ref is not None:
        ax[1].semilogy(res.t, np.abs(res.error) + 1e-12); ax[1].set_ylabel("|joint error| [rad]")
    ax[2].plot(res.t, res.tau_applied); ax[2].set_ylabel("applied torque [N m]")
    for a in ax: a.set_xlabel("t [s]"); a.grid(alpha=.3)
    return fig


def animate_result(res: SimulationResult, l1: float, l2: float, stride: int = 10, interval_ms: int = 30,
                   show_reference: bool = True) -> FuncAnimation:
    """Animate the arm from the computed joint states (frames = every ``stride``-th sample)."""
    idx = np.arange(0, len(res.t), max(1, stride))
    fig, ax = plt.subplots(figsize=(5, 5))
    R = (l1 + l2) * 1.1
    ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_aspect("equal"); ax.grid(alpha=.3)
    workspace_patch(ax, l1, l2)
    (line,) = ax.plot([], [], "-o", color="k", lw=3, ms=5)
    (tip,) = ax.plot([], [], "s", color="tab:red", ms=6)
    (trace,) = ax.plot([], [], "-", color="tab:red", lw=0.8, alpha=.6)
    if show_reference and res.ee_pos_ref is not None:
        ax.plot(res.ee_pos_ref[:, 0], res.ee_pos_ref[:, 1], "g--", lw=0.8, label="reference")
        ax.legend(loc="upper right", fontsize=7)
    txt = ax.text(0.02, 0.96, "", transform=ax.transAxes, va="top")

    def update(n):
        k = idx[n]; pts = link_positions(res.q[k], l1, l2)
        line.set_data(pts[:, 0], pts[:, 1]); tip.set_data([pts[-1, 0]], [pts[-1, 1]])
        trace.set_data(res.ee_pos[: k + 1, 0], res.ee_pos[: k + 1, 1]); txt.set_text(f"t = {res.t[k]:.2f} s")
        return line, tip, trace, txt

    anim = FuncAnimation(fig, update, frames=len(idx), interval=interval_ms, blit=False)
    plt.close(fig)
    return anim


def show_animation(anim):
    """Display in a Jupyter notebook; silently does nothing elsewhere (e.g. headless tests)."""
    if not in_notebook():
        return None
    from IPython.display import HTML, display
    display(HTML(anim.to_jshtml()))

"""Plots for bifurcation diagrams, two-parameter planes and basins."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from .analysis.basins import ESCAPED, BasinMap
from .analysis.continuation import Diagram
from .analysis.cycles import Cycle
from .analysis.two_param import TwoParamResult

# NLD-Lab palette (validated for colour-blind separation on light backgrounds): teal for equilibria and
# Hopf curves, amber for limit cycles and folds of cycles; stable solid, unstable dashed or hollow.
TEAL, AMBER, INK, MUTED, GRID = "#0D9488", "#B45309", "#1F2328", "#57606A", "#E8E3D8"
STABLE, UNSTABLE = TEAL, TEAL
CYCLE_STABLE, CYCLE_UNSTABLE = AMBER, AMBER
MARKERS = {"LP": ("s", "LP"), "BP": ("D", "BP"), "H": ("o", "H")}


def plot_diagram_1d(diagram: Diagram, coord: int = 0, cycles: list[tuple[float, Cycle]] | None = None,
                    ax=None, title: str | None = None):
    """Equilibrium branches (stable solid, unstable dashed), special points, and cycle extremes.

    ``cycles`` is a list of (parameter value, Cycle); each cycle is drawn as its
    max and min of the chosen coordinate.
    """
    ax = ax or plt.subplots(figsize=(7, 4.5))[1]
    for b in diagram.branches:
        for s, e, st in b.stability_segments():
            ax.plot(b.p[s:e], b.x[s:e, coord], color=STABLE if st else UNSTABLE,
                    ls="-" if st else "--", lw=2.2 if st else 1.6)
    for sp_ in diagram.special:
        m, _ = MARKERS[sp_.kind]
        ax.plot(sp_.p, sp_.x[coord], m, ms=7, mfc=INK, mec="white", mew=1.5, zorder=5)
        label = sp_.kind if sp_.kind != "H" else f"H ({sp_.data.get('type', '')[:3]})"
        ax.annotate(label, (sp_.p, sp_.x[coord]), textcoords="offset points", xytext=(6, 6), fontsize=9)
    if cycles:
        for stable in (True, False):
            pts = sorted((p, c) for p, c in cycles if c.stable == stable)
            if not pts:
                continue
            ps = np.array([p for p, _ in pts])
            col = CYCLE_STABLE if stable else CYCLE_UNSTABLE
            for arr in ([c.x_max[coord] for _, c in pts], [c.x_min[coord] for _, c in pts]):
                ax.plot(ps, arr, "-" if stable else "--", marker="o", color=col, ms=3.5, lw=2 if stable else 1.5,
                        mfc=col if stable else "white")
            ax.plot([], [], "-" if stable else "--", color=col, label=f"{'stable' if stable else 'unstable'} cycle (max/min)")
    ax.plot([], [], "-", color=STABLE, label="stable equilibrium")
    ax.plot([], [], "--", color=UNSTABLE, label="unstable equilibrium")
    ax.set_xlabel(diagram.param)
    names = getattr(diagram, "states", None) or []
    ax.set_ylabel(names[coord] if coord < len(names) else f"state {coord}")
    ax.set_title(title or f"{diagram.system}: bifurcation diagram in {diagram.param}")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, color=GRID)
    return ax


def plot_two_param(result: TwoParamResult, lpc: dict | None = None, ax=None, title: str | None = None):
    """Fold, Hopf (super/subcritical), branch-point and fold-of-cycles curves with codim-2 points."""
    ax = ax or plt.subplots(figsize=(6.5, 5))[1]
    lp = result.curve("LP")
    if lp["p1"].size:
        ax.plot(lp["p1"], lp["p2"], "s", ms=3.5, color=INK, label="fold (LP)")
    bp = result.curve("BP")
    if bp["p1"].size:
        ax.plot(bp["p1"], bp["p2"], "D", ms=3.5, color=MUTED, label="branch point (BP)")
    h = result.curve("H")
    if h["p1"].size:
        sup = h["l1"] < 0
        ax.plot(h["p1"][sup], h["p2"][sup], "o", ms=4.5, color=TEAL, label="Hopf, supercritical")
        ax.plot(h["p1"][~sup], h["p2"][~sup], "o", ms=4.5, mfc="white", mew=1.5, color=TEAL, label="Hopf, subcritical")
    if lpc is not None and len(lpc["p1"]):
        order = np.argsort(lpc["p2"])
        ax.plot(lpc["p1"][order], lpc["p2"][order], "-", lw=2.2, color=AMBER, label="fold of cycles (LPC)")
    for c in result.codim2:
        ax.plot(c.p1, c.p2, "*", ms=14, color=INK, mec="white", zorder=6)
        ax.annotate(c.kind, (c.p1, c.p2), textcoords="offset points", xytext=(8, -12), fontsize=10, weight="bold")
    ax.set_xlabel(result.p1)
    ax.set_ylabel(result.p2)
    ax.set_xlim(*result.p1_range)
    ax.set_title(title or f"{result.system}: two-parameter diagram")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)
    return ax


def plot_basins(bm: BasinMap, ax=None, title: str | None = None):
    """Basins of attraction: one colour per stable equilibrium, plus 'other' and 'escaped'."""
    line = bm.labels.shape[0] == 1          # one-state system: the phase line
    ax = ax or plt.subplots(figsize=(6, 1.8) if line else (6, 5))[1]
    k = len(bm.attractors)
    palette = ["#9ED9D1", "#F2C98F", "#B9C7E8", "#D8C2E6"][:k] + ["#E8E3D8", "#57606A"]
    shifted = np.where(bm.labels == ESCAPED, k + 1, bm.labels)
    ax.imshow(shifted, origin="lower", extent=bm.extent, aspect="auto",
              cmap=ListedColormap(palette), vmin=0, vmax=k + 1, interpolation="nearest")
    for i, a in enumerate(bm.attractors):
        ax.plot(a.x[0], 0.5 if line else a.x[1], "ko", ms=5)
    ax.set_xlabel(bm.axes[0])
    if line:
        ax.set_yticks([])
    else:
        ax.set_ylabel(bm.axes[1])
    shown = [i for i in range(k + 2) if not (line and i == k)]       # no cycles on a phase line
    handles = [plt.Rectangle((0, 0), 1, 1, color=palette[i]) for i in shown]
    names = [([f"equilibrium {i}" for i in range(k)] + ["other attractor (cycle)", "escaped"])[i] for i in shown]
    ax.legend(handles, names, fontsize=8, loc="upper right")
    ax.set_title(title or "Basins of attraction")
    return ax


def plot_probability_chart(prob, p1_values, p2_values, p1: str, p2: str, ax=None, title=None, overlays=None):
    """Probability of converging to the equilibrium (Kuptsov et al. 2026, Fig. 3)."""
    ax = ax or plt.subplots(figsize=(6, 5))[1]
    im = ax.pcolormesh(p1_values, p2_values, prob, cmap="magma_r", vmin=0, vmax=1, shading="nearest")
    plt.colorbar(im, ax=ax, label="p (converge to equilibrium)")
    for ov in overlays or []:
        ax.plot(ov["x"], ov["y"], ov.get("fmt", "-"), color=ov.get("color", "cyan"), lw=2, label=ov.get("label"))
    if overlays:
        ax.legend(fontsize=8, loc="lower left")
    ax.set_xlabel(p1)
    ax.set_ylabel(p2)
    ax.set_title(title or "Probability chart")
    return ax


def _installed() -> set:
    from matplotlib import font_manager
    return {f.name for f in font_manager.fontManager.ttflist}


def apply_style() -> None:
    """The NLD-Lab figure style: light paper background in both app themes, quiet axes, readable labels."""
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "savefig.facecolor": "#FFFFFF",
        "axes.edgecolor": "#C9C3B6", "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titleweight": "bold",
        "axes.titlesize": 12, "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED,
        "text.color": INK, "legend.frameon": False, "legend.fontsize": 9,
        "font.family": "sans-serif",
        "font.sans-serif": [f for f in ("Inter", "Segoe UI", "Helvetica Neue", "Arial") if f in _installed()] + ["DejaVu Sans"],
        "axes.prop_cycle": plt.cycler(color=[TEAL, AMBER, "#4B5FA8", "#8F4A86", MUTED]),
        "lines.linewidth": 2.0,
    })

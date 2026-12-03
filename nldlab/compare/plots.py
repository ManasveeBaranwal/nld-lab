"""Figures comparing learned and true bifurcation structure."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

TRUE_H, TRUE_LPC = "#c0392b", "#1e8449"
LEARN_H, LEARN_LPC = "#e67e22", "#2e5fd1"


def _line(ax, pts, color, ls="-", lw=2.0, label=None, marker=None):
    if not pts:
        return
    a = np.array(sorted(pts))
    ax.plot(a[:, 1], a[:, 0], ls, color=color, lw=lw, label=label, marker=marker, ms=4)


def plot_model_vs_truth(results: dict, name: str, ax=None, p1_range=None, p2_range=None, title=None):
    """One panel: true Hopf / fold-of-cycles curves and Bautin point, with the model's on top.

    If probability charts were computed, the model's chart is drawn underneath.
    """
    ax = ax or plt.subplots(figsize=(5.2, 4.4))[1]
    truth = results["truth"]
    cur = results["models"][name]["curves"]
    m = results["models"][name]["metrics"]
    prob = results.get("prob", {}).get(name)
    if prob is not None and "prob_axes" in results:
        xv, yv = results["prob_axes"]
        ax.pcolormesh(xv, yv, np.array(prob), cmap="RdPu", vmin=0, vmax=1, shading="nearest", alpha=0.85)
    _line(ax, [(h[0], h[1]) for h in truth["hopf"]], TRUE_H, "-", 2.5, "true Hopf")
    _line(ax, truth["lpc"], TRUE_LPC, "-", 2.5, "true fold of cycles")
    _line(ax, truth.get("cyc_end") or [], TRUE_LPC, ":", 2.5, "true cycle end (homoclinic)")
    for g in truth["gh"]:
        ax.plot(g[0], g[1], "*", ms=16, color="black", zorder=6, label="true Bautin (GH)")
    hl = [(h[0], h[1]) for h in cur["hopf"]]
    if hl:
        a = np.array(cur["hopf"])
        sup = a[:, 2] < 0
        ax.plot(a[sup, 1], a[sup, 0], "o", color=LEARN_H, ms=6, label="model Hopf/NS, super")
        ax.plot(a[~sup, 1], a[~sup, 0], "o", mfc="white", color=LEARN_H, ms=6, label="model Hopf/NS, sub")
    _line(ax, cur["lpc"], LEARN_LPC, "--", 1.8, "model fold of cycles", marker="x")
    _line(ax, cur.get("cyc_end") or [], LEARN_LPC, ":", 1.8, "model cycle end (homoclinic)", marker="+")
    for g in cur["gh"]:
        ax.plot(g[0], g[1], "*", ms=14, color=LEARN_H, mec="black", zorder=7, label="model Bautin")
    if p1_range:
        ax.set_xlim(*p1_range)
    if p2_range:
        ax.set_ylim(*p2_range)
    ax.set_xlabel(truth["p1"])
    ax.set_ylabel(truth["p2"])
    verdict = "replicates" if m.get("replicates") else "does not replicate"
    sub = f"Hopf err {m.get('hopf_err', np.nan):.3f}, GH err {m.get('gh_err', np.nan):.3f}, LPC err {m.get('lpc_err', np.nan):.3f}"
    ax.set_title(title or f"{name}: {verdict}\n{sub}", fontsize=9)
    ax.grid(alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), fontsize=7, loc="lower left")
    return ax


def plot_scorecard_grid(results: dict, p1_range=None, p2_range=None, ncols: int = 3):
    names = list(results["models"])
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.3 * ncols, 4.6 * nrows), squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        plot_model_vs_truth(results, name, ax, p1_range, p2_range)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def plot_scorecard_1d(results: dict, coord: int = 0, ncols: int = 3):
    """True one-parameter bifurcation diagram next to each model's, with the verdict in each title."""
    from ..plotting import plot_diagram_1d

    diagrams = results.get("_diagrams", {})
    names = ["truth"] + [n for n in results["models"] if n in diagrams]
    ncols = min(ncols, len(names))
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 3.6 * nrows), squeeze=False)
    truth = diagrams.get("truth")
    for ax, name in zip(axes.flat, names):
        d = diagrams[name]
        if name == "truth":
            title = "truth"
        else:
            m = results["models"][name]["metrics"]
            title = f"{name}: {'replicates' if m.get('replicates') else 'fails'}"
        plot_diagram_1d(d, coord=coord, ax=ax, title=title)
        if truth is not None and name != "truth":
            for b in truth.branches:
                ax.plot(b.p, b.x[:, coord], color="0.6", lw=4, alpha=0.25, zorder=0)
        if name != "truth" and ax.get_legend() is not None:
            ax.get_legend().remove()
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    return fig

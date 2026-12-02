"""Ground truth for Kuptsov, Panyushev & Stankevich, Chaos 36, 053138 (2026).

Recomputes, with the NLD-Lab analysis engine, the reference results that the
paper's neural-network maps are compared against:

  fig1b  one-parameter diagram of model (3) at beta = 0.07 (equilibria + cycles)
  fig2   basins of attraction of model (3) at lam = -1.78, -1.0, -0.1
  fig3   two-parameter diagrams of models (3) and (4): Hopf line, fold-of-cycles
         curve, Bautin point, over the probability that a random initial
         condition converges to the equilibrium

Run from the repo root:
    python examples/01_paper1_ground_truth.py           # full resolution, a few minutes
    python examples/01_paper1_ground_truth.py --quick   # coarse, about a minute
Figures are written to runs/paper1/.
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nldlab import get_system
from nldlab.analysis import (
    basin_map,
    bifurcation_diagram_1d,
    cycle_fold_curve,
    equilibrium_probability_chart,
    find_planar_cycles,
    two_parameter_scan,
)
from nldlab.plotting import plot_basins, plot_diagram_1d, plot_two_param

OUT = Path("runs/paper1")


def log(msg, t0):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def fig1b(quick, t0):
    s = get_system("vdp_subcritical")
    d = bifurcation_diagram_1d(s, "lam", (-2.0, 1.0))
    log(d.summary(), t0)
    lams = np.linspace(-1.95, 0.95, 16 if quick else 40)
    cycles = [(lam, c) for lam in lams for c in find_planar_cycles(s, {"lam": lam}, center=[0, 0])]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    plot_diagram_1d(d, coord=0, cycles=cycles, ax=ax,
                    title="Model (3), beta = 0.07: equilibrium and cycles (x max/min)")
    fig.tight_layout()
    fig.savefig(OUT / "fig1b_model3_diagram.png", dpi=150)
    plt.close(fig)
    log("fig1b saved", t0)


def fig2(quick, t0):
    s = get_system("vdp_subcritical")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, lam in zip(axes, (-1.78, -1.0, -0.1)):
        bm = basin_map(s, {"lam": lam}, resolution=80 if quick else 200, t_end=40)
        plot_basins(bm, ax=ax, title=f"Model (3), lam = {lam}")
        log(f"basins lam={lam}: {bm.fractions()}", t0)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_model3_basins.png", dpi=150)
    plt.close(fig)


def fig3(quick, t0):
    n = 18 if quick else 45
    samples = 60 if quick else 300
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Model (3) in (lam, beta)
    s3 = get_system("vdp_subcritical")
    lam = np.linspace(-3, 1, n)
    beta = np.linspace(0.02, 0.1, n)
    P3 = equilibrium_probability_chart(s3, "lam", lam, "beta", beta, n_samples=samples, t_end=30)
    log("model 3 probability chart done", t0)
    r3 = two_parameter_scan(s3, "lam", "beta", p2_values=np.linspace(0.02, 0.1, 5))
    lpc3 = cycle_fold_curve(s3, "lam", "beta", np.linspace(0.1, 0.0415, 8 if quick else 16), center=[0, 0])
    log(f"model 3 curves: {r3.summary()}", t0)

    # Model (4) in (lam, mu)
    s4 = get_system("vdp_bautin")
    mu = np.linspace(-1, 5, n)
    P4 = equilibrium_probability_chart(s4, "lam", lam, "mu", mu, n_samples=samples, t_end=30)
    log("model 4 probability chart done", t0)
    r4 = two_parameter_scan(s4, "lam", "mu", p2_values=np.linspace(-0.93, 4.9, 7))
    lpc4 = cycle_fold_curve(s4, "lam", "mu", np.linspace(4.85, 0.05, 10 if quick else 24), center=[0, 0])
    log(f"model 4 curves: {r4.summary()}", t0)

    for ax, P, xv, yv, res, lpc, ttl in (
        (axes[0], P3, lam, beta, r3, lpc3, "Model (3): lam vs beta"),
        (axes[1], P4, lam, mu, r4, lpc4, "Model (4): lam vs mu"),
    ):
        im = ax.pcolormesh(xv, yv, P, cmap="RdPu", vmin=0, vmax=1, shading="nearest")
        plot_two_param(res, lpc=lpc, ax=ax, title=ttl)
        ax.set_ylim(yv[0], yv[-1])
        fig.colorbar(im, ax=ax, label="p (converge to equilibrium)")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_two_parameter.png", dpi=150)
    plt.close(fig)
    log("fig3 saved", t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="coarse grids for a fast check")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fig1b(args.quick, t0)
    fig2(args.quick, t0)
    fig3(args.quick, t0)
    log(f"done, figures in {OUT.resolve()}", t0)


if __name__ == "__main__":
    main()

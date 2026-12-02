"""Quick start: define a system as text and get its bifurcation structure.

Run from the repo root:  python examples/00_quickstart.py
"""
import matplotlib

matplotlib.use("Agg")
import numpy as np

from nldlab import ODESystem
from nldlab.analysis import (
    bifurcation_diagram_1d,
    find_equilibria,
    find_planar_cycles,
    format_summary,
    symbolic_summary,
    two_parameter_scan,
)
from nldlab.plotting import plot_diagram_1d

# 1. Write the system: x'' - (lam + mu*x^2 - x^4) x' + w0^2 x = 0 as two first-order equations.
system = ODESystem(
    name="my_oscillator",
    states=["x", "y"],
    params={"lam": -0.5, "mu": 3.0, "w0": 5.1},
    equations={"x": "y", "y": "(lam + mu*x^2 - x^4)*y - w0^2*x"},
    param_ranges={"lam": (-3, 1), "mu": (-1, 5)},
    region={"x": (-3.3, 3.3), "y": (-29, 29)},
)

# 2. Exact analysis where SymPy can do it.
print(format_summary(symbolic_summary(system)))

# 3. Equilibria and stability at the current parameters.
for eq in find_equilibria(system):
    print(eq)

# 4. One-parameter diagram: branches, folds, branch points, Hopf points (with l1).
diagram = bifurcation_diagram_1d(system, "lam")
print(diagram.summary())

# 5. Limit cycles (planar systems): both stable and unstable ones.
cycles = find_planar_cycles(system, {"lam": -0.5}, center=[0, 0])
for c in cycles:
    print(c)

# 6. Two-parameter scan: Hopf curve and codimension-2 points (here the Bautin point).
result = two_parameter_scan(system, "lam", "mu", p2_values=np.linspace(-0.9, 4.9, 7))
print(result.summary())

ax = plot_diagram_1d(diagram, cycles=[(-0.5, c) for c in cycles])
ax.figure.savefig("quickstart_diagram.png", dpi=120)
print("saved quickstart_diagram.png")

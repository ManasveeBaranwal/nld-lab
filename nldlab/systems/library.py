"""Benchmark systems with known bifurcation results.

Each factory returns an :class:`ODESystem`. The ``known`` field records exact
(or, where marked, approximate) results so the analysis engine can be tested
against them.

Van der Pol variants follow Kuptsov, Panyushev & Stankevich, Chaos 36, 053138
(2026): models (3) and (4) there, written in first-order form with y = dx/dt.
"""
from __future__ import annotations

from typing import Callable

from .system import ODESystem


def saddle_node() -> ODESystem:
    return ODESystem(
        name="saddle_node",
        states=["x"],
        params={"r": -1.0},
        equations=["r + x**2"],
        param_ranges={"r": (-1.0, 1.0)},
        region={"x": (-3.0, 3.0)},
        description="Saddle-node normal form.",
        known={"LP": [{"r": 0.0, "x": [0.0]}]},
    )


def pitchfork() -> ODESystem:
    return ODESystem(
        name="pitchfork",
        states=["x"],
        params={"r": -1.0},
        equations=["r*x - x**3"],
        param_ranges={"r": (-1.0, 1.0)},
        region={"x": (-3.0, 3.0)},
        description="Supercritical pitchfork normal form.",
        known={"BP": [{"r": 0.0, "x": [0.0]}]},
    )


def transcritical() -> ODESystem:
    return ODESystem(
        name="transcritical",
        states=["x"],
        params={"r": -1.0},
        equations=["r*x - x**2"],
        param_ranges={"r": (-1.0, 1.0)},
        region={"x": (-3.0, 3.0)},
        description="Transcritical normal form.",
        known={"BP": [{"r": 0.0, "x": [0.0]}]},
    )


def hopf_normal_form(a: float = -1.0, omega: float = 1.0) -> ODESystem:
    return ODESystem(
        name="hopf_normal_form",
        states=["x", "y"],
        params={"mu": -0.5, "a": a, "omega": omega},
        equations=[
            "mu*x - omega*y + a*x*(x**2 + y**2)",
            "omega*x + mu*y + a*y*(x**2 + y**2)",
        ],
        param_ranges={"mu": (-1.0, 1.0)},
        region={"x": (-2.0, 2.0), "y": (-2.0, 2.0)},
        description="Hopf normal form; a < 0 supercritical, a > 0 subcritical.",
        # With unit-norm eigenvectors (Kuznetsov's convention) l1 = 2a/omega.
        known={"H": [{"mu": 0.0, "x": [0.0, 0.0], "omega": omega, "l1": 2 * a / omega}]},
    )


def bautin_normal_form() -> ODESystem:
    rhs = "(b1 + b2*(x**2 + y**2) - (x**2 + y**2)**2)"
    return ODESystem(
        name="bautin_normal_form",
        states=["x", "y"],
        params={"b1": -0.5, "b2": 1.0},
        equations=[f"x*{rhs} - y", f"x + y*{rhs}"],
        param_ranges={"b1": (-1.0, 0.5), "b2": (-1.0, 2.0)},
        region={"x": (-2.0, 2.0), "y": (-2.0, 2.0)},
        description="Bautin (generalised Hopf) normal form in polar form r' = r(b1 + b2 r^2 - r^4).",
        known={
            "H": "b1 = 0, l1 = 2*b2",
            "GH": [{"b1": 0.0, "b2": 0.0}],
            "LPC": "b1 = -b2**2/4 with cycle radius sqrt(b2/2), for b2 > 0",
        },
    )


def bogdanov_takens() -> ODESystem:
    return ODESystem(
        name="bogdanov_takens",
        states=["x", "y"],
        params={"b1": -0.5, "b2": -1.0},
        equations=["y", "b1 + b2*x + x**2 - x*y"],
        param_ranges={"b1": (-1.0, 1.0), "b2": (-2.0, 2.0)},
        region={"x": (-3.0, 3.0), "y": (-3.0, 3.0)},
        description="Bogdanov-Takens normal form.",
        known={
            "LP": "b1 = b2**2/4 at x = -b2/2",
            "H": "b1 = 0 for b2 < 0, at x = 0",
            "BT": [{"b1": 0.0, "b2": 0.0}],
        },
    )


def van_der_pol(w0: float = 5.1) -> ODESystem:
    return ODESystem(
        name="van_der_pol",
        states=["x", "y"],
        params={"lam": 0.5, "w0": w0},
        equations=["y", "(lam - x**2)*y - w0**2*x"],
        param_ranges={"lam": (-2.0, 1.0)},
        region={"x": (-3.0, 3.0), "y": (-20.0, 20.0)},
        description="Classical van der Pol oscillator, Kuptsov et al. model (1).",
        known={"H": [{"lam": 0.0, "x": [0.0, 0.0], "type": "supercritical"}]},
    )


def vdp_subcritical(w0: float = 5.1) -> ODESystem:
    return ODESystem(
        name="vdp_subcritical",
        states=["x", "y"],
        params={"lam": 0.5, "beta": 0.07, "w0": w0},
        equations=["y", "(lam + x**2 - beta*x**4)*y - w0**2*x"],
        param_ranges={"lam": (-3.0, 1.0), "beta": (0.02, 0.1)},
        region={"x": (-10.0, 10.0), "y": (-135.0, 135.0)},
        description="Van der Pol with subcritical Hopf, Kuptsov et al. model (3).",
        known={
            "H": [{"lam": 0.0, "x": [0.0, 0.0], "type": "subcritical"}],
            # First-order averaging; the true curve is close but not identical.
            "LPC_approx": "lam = -1/(8*beta)",
        },
    )


def vdp_bautin(w0: float = 5.1) -> ODESystem:
    return ODESystem(
        name="vdp_bautin",
        states=["x", "y"],
        params={"lam": 0.5, "mu": 3.0, "w0": w0},
        equations=["y", "(lam + mu*x**2 - x**4)*y - w0**2*x"],
        param_ranges={"lam": (-3.0, 1.0), "mu": (-1.0, 5.0)},
        region={"x": (-3.3, 3.3), "y": (-29.0, 29.0)},
        description="Van der Pol with a Bautin point, Kuptsov et al. model (4).",
        known={
            "H": "lam = 0; supercritical for mu < 0, subcritical for mu > 0",
            "GH": [{"lam": 0.0, "mu": 0.0}],
            "LPC_approx": "lam = -mu**2/8",
        },
    )


def brusselator() -> ODESystem:
    return ODESystem(
        name="brusselator",
        states=["x", "y"],
        params={"A": 1.0, "B": 1.5},
        equations=["A - (B + 1)*x + x**2*y", "B*x - x**2*y"],
        param_ranges={"B": (1.0, 3.0), "A": (0.5, 1.5)},
        region={"x": (0.0, 5.0), "y": (0.0, 5.0)},
        description="Brusselator chemical oscillator.",
        known={"H": "B = 1 + A**2 at (x, y) = (A, B/A)"},
    )


def fitzhugh_nagumo() -> ODESystem:
    return ODESystem(
        name="fitzhugh_nagumo",
        states=["v", "w"],
        params={"I": 0.0, "a": 0.7, "b": 0.8, "eps": 0.08},
        equations=["v - v**3/3 - w + I", "eps*(v + a - b*w)"],
        param_ranges={"I": (0.0, 1.5)},
        region={"v": (-2.5, 2.5), "w": (-1.0, 2.0)},
        description="FitzHugh-Nagumo neuron model.",
    )


def duffing() -> ODESystem:
    return ODESystem(
        name="duffing",
        states=["x", "y"],
        params={"alpha": 1.0, "delta": 0.3},
        equations=["y", "-delta*y - alpha*x - x**3"],
        param_ranges={"alpha": (-1.0, 1.0)},
        region={"x": (-2.0, 2.0), "y": (-2.0, 2.0)},
        description="Unforced damped Duffing oscillator; double well for alpha < 0.",
        known={"BP": [{"alpha": 0.0, "x": [0.0, 0.0]}]},
    )


def lorenz() -> ODESystem:
    return ODESystem(
        name="lorenz",
        states=["x", "y", "z"],
        params={"sigma": 10.0, "rho": 0.5, "beta": 8.0 / 3.0},
        equations=["sigma*(y - x)", "x*(rho - z) - y", "x*y - beta*z"],
        param_ranges={"rho": (0.5, 30.0)},
        region={"x": (-25.0, 25.0), "y": (-30.0, 30.0), "z": (0.0, 50.0)},
        description="Lorenz system.",
        known={
            "BP": [{"rho": 1.0, "x": [0.0, 0.0, 0.0]}],
            "H": "rho = sigma*(sigma + beta + 3)/(sigma - beta - 1), subcritical",
        },
    )


LIBRARY: dict[str, Callable[[], ODESystem]] = {
    "saddle_node": saddle_node,
    "pitchfork": pitchfork,
    "transcritical": transcritical,
    "hopf_normal_form": hopf_normal_form,
    "bautin_normal_form": bautin_normal_form,
    "bogdanov_takens": bogdanov_takens,
    "van_der_pol": van_der_pol,
    "vdp_subcritical": vdp_subcritical,
    "vdp_bautin": vdp_bautin,
    "brusselator": brusselator,
    "fitzhugh_nagumo": fitzhugh_nagumo,
    "duffing": duffing,
    "lorenz": lorenz,
}


def list_systems() -> list[str]:
    return sorted(LIBRARY)


def get_system(name: str, **kwargs) -> ODESystem:
    try:
        return LIBRARY[name](**kwargs)
    except KeyError:
        raise KeyError(f"Unknown system '{name}'. Available: {list_systems()}") from None

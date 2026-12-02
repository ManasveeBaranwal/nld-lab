"""Rule-based model recommendations from the features of a system.

The rules are deliberately simple and transparent: each recommendation comes
with the reasons that produced it and any cautions. (An LLM layer that explains
and discusses these recommendations is planned for Phase 5; the choice itself
stays rule-based so it is reproducible and testable.)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import sympy as sp

from ..analysis.equilibria import find_equilibria
from ..systems.system import ODESystem


@dataclass
class SystemFeatures:
    n_states: int
    n_vary: int
    polynomial: bool
    degree: int | None
    odd_symmetric: bool
    max_rate: float            # largest |eigenvalue| of the Jacobian over the region
    stiff: bool                # max_rate * dt > 1: fast dynamics between samples
    oscillatory: bool          # some equilibrium has complex eigenvalues
    n_equilibria: tuple[int, int]
    notes: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


@dataclass
class Recommendation:
    name: str
    kind: str
    score: float
    arch: dict
    train: dict
    reasons: list[str]
    cautions: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def system_features(system: ODESystem, vary: list[str], dt: float = 0.01, samples: int = 6, seed: int = 0) -> SystemFeatures:
    syms = system.x_sym + [system.p_sym[list(system.params).index(v)] for v in vary]
    poly, degree = True, 0
    for e in system.f_expr:
        if not e.is_polynomial(*syms):
            poly = False
            break
        degree = max(degree, sp.Poly(e, *syms).total_degree() if e.free_symbols & set(syms) else 0)
    sub = {x: -x for x in system.x_sym}
    odd = all(sp.simplify(e.subs(sub, simultaneous=True) + e) == 0 for e in system.f_expr)

    rng = np.random.default_rng(seed)
    lo, hi = system.region_box()
    ranges = {v: system.param_ranges.get(v, (system.params[v], system.params[v])) for v in vary}
    rate, osc, counts = 0.0, False, []
    for _ in range(samples):
        pd = system.param_dict(**{v: rng.uniform(*ranges[v]) for v in vary})
        for x in lo + (hi - lo) * rng.random((40, system.n)):
            rate = max(rate, float(np.max(np.abs(np.linalg.eigvals(system.jac(x, pd))))))
        eqs = find_equilibria(system, pd, n_starts=40)
        counts.append(len(eqs))
        osc |= any(np.any(np.abs(e.eigenvalues.imag) > 1e-9) for e in eqs)
    notes = []
    if system.n >= 3:
        notes.append("Three or more states: chaotic behaviour is possible; trajectory error alone is then a poor yardstick.")
    return SystemFeatures(system.n, len(vary), poly, degree if poly else None, odd, rate, rate * dt > 1.0, osc,
                          (min(counts), max(counts)) if counts else (0, 0), notes)


def recommend(system: ODESystem, vary: list[str], dt: float = 0.01, features: SystemFeatures | None = None,
              epochs: int = 300) -> tuple[SystemFeatures, list[Recommendation]]:
    """Ranked model recommendations, each with reasons, cautions and suggested settings."""
    F = features or system_features(system, vary, dt)
    recs: list[Recommendation] = []

    # SINDy
    if F.polynomial and F.degree is not None and F.degree <= 6 and F.n_states + F.n_vary <= 6:
        cautions = []
        if F.stiff:
            cautions.append(f"Fast dynamics (rate up to {F.max_rate:.0f}/time) need finely sampled data; "
                            "a dt = 0.001 dataset is generated for SINDy automatically.")
        recs.append(Recommendation(
            "sindy", "sindy", 0.95, {"degree": int(F.degree)}, {},
            [f"The right-hand side is a polynomial of degree {F.degree} in the states and varied parameters, "
             "so a polynomial library contains the exact equations.",
             "Returns readable equations, which the analysis engine studies exactly."], cautions))
    else:
        why = "non-polynomial terms (e.g. sin, exp)" if not F.polynomial else f"degree {F.degree} or too many variables"
        recs.append(Recommendation(
            "sindy", "sindy", 0.3, {"degree": 3}, {},
            ["Gives readable equations when it works."],
            [f"The system has {why}, outside what a polynomial library represents exactly."]))

    # BifNet with knowledge losses
    arch = {"hidden": 64, "depth": 3, "odd": bool(F.odd_symmetric)}
    reasons = ["Trained on the analysis engine's knowledge: g = 0 at the true equilibria, the true Jacobian there, "
               "and the true dynamics outside the training region. Aimed at placing bifurcations correctly."]
    if F.odd_symmetric:
        reasons.append("The system is odd-symmetric, f(-u) = -f(u); building this into the network rules out "
                       "asymmetric spurious fixed points.")
    if F.oscillatory:
        reasons.append("Equilibria with complex eigenvalues suggest Hopf bifurcations, whose location depends on the "
                       "Jacobian the knowledge loss targets.")
    recs.append(Recommendation("bifnet", "bifnet", 0.9 if F.n_vary else 0.6, arch,
                               {"epochs": epochs, "w_eq": 1.0, "w_jac": 0.1, "w_far": 0.01}, reasons,
                               ["Several times slower per epoch than the other networks."]))

    # Paper 1 baseline
    recs.append(Recommendation(
        "euler_map", "euler_map", 0.7, {"n_hidden": 100}, {"epochs": epochs},
        ["The published method (Kuptsov, Panyushev & Stankevich, Chaos 2026), N_h = 100: "
         "the reference every other model is compared with."]))

    # Neural ODE
    node_reasons = ["Learns a continuous vector field, analysed directly as a flow."]
    node_score = 0.6
    if F.stiff:
        node_score = 0.75
        node_reasons.append("The dynamics are fast relative to the sampling step; a continuous model can be "
                            "integrated with sub-steps where discrete maps cannot.")
    recs.append(Recommendation("neural_ode", "neural_ode", node_score, {"hidden": 64, "depth": 2},
                               {"epochs": epochs}, node_reasons))

    # Ablation and plain baseline
    recs.append(Recommendation(
        "bifnet_plain", "bifnet", 0.55, dict(arch), {"epochs": epochs},
        ["Same network as BifNet without the knowledge losses: separates the effect of the architecture "
         "from the effect of the training targets."]))
    recs.append(Recommendation("mlp_map", "mlp_map", 0.5, {"hidden": 64, "depth": 2}, {"epochs": epochs},
                               ["A plain network map: the simplest baseline."]))

    if F.n_states >= 3:
        for r in recs:
            if r.kind in ("mlp_map", "euler_map", "neural_ode", "bifnet"):
                r.train["rollout"] = 5
                r.cautions.append("Trained with 5-step rollouts, which helps for chaotic or long-transient dynamics.")
    recs.sort(key=lambda r: -r.score)
    return F, recs


def explain(F: SystemFeatures, recs: list[Recommendation]) -> str:
    """Short markdown summary of the features and the ranking."""
    lines = ["**What the system looks like**", ""]
    lines.append(f"- {F.n_states} states, {F.n_vary} varied parameter(s)")
    lines.append(f"- right-hand side: {'polynomial of degree ' + str(F.degree) if F.polynomial else 'not polynomial'}")
    lines.append(f"- odd symmetry f(-u) = -f(u): {'yes' if F.odd_symmetric else 'no'}")
    lines.append(f"- fastest rate in the region: {F.max_rate:.3g} per unit time"
                 + (" (fast compared with the sampling step)" if F.stiff else ""))
    lines.append(f"- equilibria: {F.n_equilibria[0]}–{F.n_equilibria[1]}"
                 + (", some oscillatory (complex eigenvalues)" if F.oscillatory else ""))
    lines += [f"- {n}" for n in F.notes]
    lines += ["", "**Recommended, best first**", ""]
    for r in recs:
        lines.append(f"- **{r.name}** (score {r.score:.2f}): {r.reasons[0]}")
    return "\n".join(lines)

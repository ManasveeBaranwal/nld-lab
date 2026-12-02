"""LaTeX for names and expressions, so the interface can typeset the mathematics (KaTeX)."""
from __future__ import annotations

import re

import sympy as sp

ALIASES = {"lam": r"\lambda", "lamda": r"\lambda", "eps": r"\varepsilon", "om": r"\omega", "w": r"\omega",
           "sig": r"\sigma", "del": r"\delta", "gam": r"\gamma", "alp": r"\alpha", "bet": r"\beta",
           "kap": r"\kappa", "rh": r"\rho"}
GREEK = {"alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta", "iota", "kappa",
         "lambda", "mu", "nu", "xi", "pi", "rho", "sigma", "tau", "upsilon", "phi", "varphi", "chi", "psi", "omega",
         "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Phi", "Psi", "Omega"}
UNICODE = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ",
           "eta": "η", "theta": "θ", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π",
           "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ",
           "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Sigma": "Σ", "Phi": "Φ", "Omega": "Ω"}


def _base(b: str) -> str:
    if b in ALIASES:
        return ALIASES[b]
    if b in GREEK:
        return "\\" + b
    return b if len(b) == 1 else r"\mathrm{" + b + "}"


def name(n: str) -> str:
    """LaTeX for a symbol name: mu -> \\mu, lam -> \\lambda, w0 -> \\omega_{0}, x1 -> x_{1}, beta_2 -> \\beta_{2}."""
    if not n:
        return ""
    m = re.fullmatch(r"([A-Za-z]+)_?(\d+)", n) or re.fullmatch(r"([A-Za-z]+)_([A-Za-z0-9]+)", n)
    if m:
        return _base(m.group(1)) + "_{" + m.group(2) + "}"
    if re.fullmatch(r"[A-Za-z]+", n):
        return _base(n)
    return r"\mathrm{" + n.replace("_", r"\_") + "}"


def plain(n: str) -> str:
    """Unicode for plot labels: mu -> μ, lam -> λ, w0 -> ω0."""
    m = re.fullmatch(r"([A-Za-z]+)_?(\d*)", n or "")
    if not m:
        return n
    base, sub = m.group(1), m.group(2)
    key = ALIASES.get(base, "\\" + base).lstrip("\\")
    return UNICODE.get(key, UNICODE.get(base, base)) + sub if (base in ALIASES or base in UNICODE) else n


def symbol_names(names) -> dict:
    return {sp.Symbol(n): name(n) for n in names}


def expr(e, names=None) -> str:
    """LaTeX of a SymPy expression, with the names typeset as above (works for symbols with assumptions too)."""
    e = sp.sympify(e)
    sn = {s: name(s.name) for s in e.free_symbols}
    return sp.latex(e, symbol_names=sn, mul_symbol=None)


def number(v: float, digits: int = 4) -> str:
    if v is None:
        return ""
    v = 0.0 if abs(v) < 1e-12 else float(v)
    s = f"{v:.{digits}g}"
    if "e" in s:
        a, b = s.split("e")
        return f"{a} \\times 10^{{{int(b)}}}"
    return s.replace("-", "-")


def equations(system) -> list[str]:
    """\\dot{x} = ... for each state."""
    return [rf"\dot{{{name(s)}}} = {expr(f)}" for s, f in zip(system.states, system.f_expr)]

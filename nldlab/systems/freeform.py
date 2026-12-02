"""Read a system written the way people write it: one box of equations, in any common notation.

    read_equations('''
        x' = y
        y' = mu (1 - x^2) y - x
    ''')
    -> states ['x', 'y'], parameters ['mu'], equations {'x': 'y', 'y': 'mu*(1 - x^2)*y - x'}

Accepted: x' = ..., dx/dt = ..., ẋ = ..., xdot = ..., LaTeX (\\dot{x} = ..., \\frac{dx}{dt} = ...,
\\lambda, \\frac{a}{b}, \\sqrt{..}), Greek letters (λ μ ω ...), powers ^ ** ² ³, implicit multiplication (2x, mu x,
mu(1-x)). Second-order equations (x'' = ...) become two first-order ones with a velocity state.
The result still goes through the strict parser (nldlab.systems.parser) before it is used.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from .parser import ALLOWED_CONSTANTS, ALLOWED_FUNCTIONS, SystemParseError

GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "eps", "ϵ": "eps", "ζ": "zeta", "η": "eta",
         "θ": "theta", "κ": "kappa", "λ": "lam", "μ": "mu", "µ": "mu", "ν": "nu", "ξ": "xi", "ρ": "rho", "σ": "sigma",
         "τ": "tau", "φ": "phi", "ϕ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega", "Ω": "Omega", "Γ": "Gamma",
         "Δ": "Delta", "Λ": "Lam", "Φ": "Phi", "Ψ": "Psi", "Θ": "Theta", "Σ": "Sigma", "Π": "Pi_"}
LATEX_GREEK = {"varepsilon": "eps", "epsilon": "eps", "varphi": "phi", "vartheta": "theta", "lambda": "lam",
               "Lambda": "Lam", **{v: v for v in ("alpha", "beta", "gamma", "delta", "zeta", "eta", "theta", "kappa",
                                                  "mu", "nu", "xi", "rho", "sigma", "tau", "phi", "chi", "psi", "omega",
                                                  "Omega", "Gamma", "Delta", "Phi", "Psi", "Theta", "Sigma")}}
SUPER = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9"}
FUNCS = set(ALLOWED_FUNCTIONS)
CONSTS = set(ALLOWED_CONSTANTS) | {"pi"}
_TOKEN = re.compile(r"\s*(?:(?P<num>\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|(?P<id>[A-Za-z_][A-Za-z0-9_]*)"
                    r"|(?P<op>\*\*|[-+*/^(),'])|(?P<bad>\S))")


@dataclass
class ReadSystem:
    states: list[str]
    equations: dict[str, str]
    params: list[str]
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- notation clean-up
def _braced(s: str, i: int) -> tuple[str, int]:
    """Content of the {...} starting at s[i] == '{', and the index after it."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    raise SystemParseError("Unbalanced braces { } in the LaTeX.")


def _latex(s: str) -> str:
    s = s.replace("$", "")
    for w in (r"\left", r"\right", r"\,", r"\;", r"\!", r"\quad", r"\displaystyle"):
        s = s.replace(w, " ")
    s = re.sub(r"\\(cdot|times)", "*", s)
    out, i = [], 0
    while i < len(s):
        m = re.match(r"\\(ddot|dot|frac|sqrt|[A-Za-z]+)", s[i:])
        if not m:
            out.append(s[i])
            i += 1
            continue
        cmd, j = m.group(1), i + m.end()
        if cmd in ("dot", "ddot"):
            if j < len(s) and s[j] == "{":
                arg, j = _braced(s, j)
            else:
                mm = re.match(r"\s*([A-Za-z][A-Za-z0-9_]*)", s[j:])
                if not mm:
                    raise SystemParseError(f"\\{cmd} needs a variable after it.")
                arg, j = mm.group(1), j + mm.end()
            out.append(arg.strip() + ("'" if cmd == "dot" else "''"))
        elif cmd == "frac":
            a, j = _braced(s, j)
            b, j = _braced(s, j)
            out.append(f"({_latex(a)})/({_latex(b)})")
        elif cmd == "sqrt":
            a, j = _braced(s, j)
            out.append(f"sqrt({_latex(a)})")
        elif cmd in LATEX_GREEK:
            out.append(LATEX_GREEK[cmd])
        else:
            out.append(cmd)           # \sin -> sin, \exp -> exp
        i = j
    s = "".join(out)
    s = re.sub(r"_\{([A-Za-z0-9]+)\}", r"_\1", s)     # subscripts x_{1} -> x_1
    return s.replace("{", "(").replace("}", ")")


def normalise(text: str) -> str:
    """Unicode, LaTeX and typography to plain ASCII math."""
    s = unicodedata.normalize("NFD", text).replace("\\\\", "\n")
    s = s.replace("̈", "''").replace("̇", "'")          # x with two dots / one dot above
    s = "".join(GREEK.get(c, c) for c in s)
    s = re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "^" + "".join(SUPER[c] for c in m.group(0)), s)
    for a, b in (("−", "-"), ("–", "-"), ("·", "*"), ("×", "*"), ("’", "'"), ("′", "'"), ("″", "''"), ("÷", "/")):
        s = s.replace(a, b)
    if "\\" in s or "{" in s:
        s = _latex(s)
    return s


# ---------------------------------------------------------------- equations
_LHS = [
    (re.compile(r"^d\^?2\s*([A-Za-z][A-Za-z0-9_]*)\s*/\s*dt\^?2$"), 2),
    (re.compile(r"^\(?d\^?2\s*([A-Za-z][A-Za-z0-9_]*)\)?\s*/\s*\(?dt\^?2\)?$"), 2),
    (re.compile(r"^\(?d\s*([A-Za-z][A-Za-z0-9_]*)\)?\s*/\s*\(?d\s*t\)?$"), 1),
    (re.compile(r"^([A-Za-z][A-Za-z0-9_]*?)_?ddot$"), 2),
    (re.compile(r"^([A-Za-z][A-Za-z0-9_]*?)_?dot$"), 1),
    (re.compile(r"^dot\(([A-Za-z][A-Za-z0-9_]*)\)$"), 1),
]


def _lhs(lhs: str) -> tuple[str, int]:
    t = lhs.strip()
    m = re.match(r"^([A-Za-z][A-Za-z0-9_]*)\s*('+)$", t)
    if m:
        return m.group(1), len(m.group(2))
    for rx, order in _LHS:
        m = rx.match(t)
        if m:
            return m.group(1), order
    raise SystemParseError(f"'{lhs.strip()}' is not a derivative. Write equations like x' = ..., dx/dt = ... "
                           "or ẋ = ..., one per line.")


def _derivative_refs(rhs: str) -> str:
    """Derivatives inside a right-hand side (x', dx/dt, xdot) as x' so they can be replaced later."""
    rhs = re.sub(r"\(?d\s*([A-Za-z][A-Za-z0-9_]*)\)?\s*/\s*\(?d\s*t\)?", r"\1'", rhs)
    return re.sub(r"\b([A-Za-z][A-Za-z0-9_]*?)_?dot\b", r"\1'", rhs)


GREEK_WORDS = set(LATEX_GREEK.values()) | set(GREEK.values())


def split_glued(name: str, states: set[str]) -> list[str]:
    """'xy' -> ['x', 'y'] and 'mux' -> ['mu', 'x'] when the pieces are states and parameter-like names.
    Names that are themselves a state, a function, a constant or a Greek word are never split."""
    if name in states or name in FUNCS or name in CONSTS or name in GREEK_WORDS:
        return [name]
    piece = re.compile(r"[A-Za-z][0-9]*")
    best: dict[int, list[str]] = {0: []}
    for i in range(len(name)):
        if i not in best:
            continue
        cands = [w for w in states | GREEK_WORDS if name.startswith(w, i)]
        m = piece.match(name, i)
        if m:
            cands.append(m.group(0))
        for w in cands:
            j = i + len(w)
            if j not in best or len(best[i]) + 1 < len(best[j]):
                best[j] = best[i] + [w]
    seg = best.get(len(name))
    if seg and len(seg) > 1 and any(w in states for w in seg):
        return seg
    return [name]


def _implicit_products(rhs: str, derivs: dict[str, str], states: set[str] | None = None,
                       notes: list[str] | None = None) -> str:
    """Tokenise, replace x' by its velocity state, and insert * where multiplication is implied."""
    toks, pos = [], 0
    while pos < len(rhs):
        m = _TOKEN.match(rhs, pos)
        if not m or m.end() == pos:
            break
        pos = m.end()
        if m.group("bad"):
            raise SystemParseError(f"Unexpected character '{m.group('bad')}' in '{rhs.strip()}'.")
        kind = m.lastgroup
        val = m.group(kind)
        if kind == "op" and val == "'":
            if not toks or toks[-1][0] != "id":
                raise SystemParseError(f"A ' must follow a variable in '{rhs.strip()}'.")
            name = toks[-1][1]
            if name not in derivs:
                raise SystemParseError(f"{name}' appears on a right-hand side, but {name} has no second-order equation.")
            toks[-1] = ("id", derivs[name])
            continue
        if kind == "id" and val == "lambda":
            val = "lam"
        if kind == "id" and states is not None and val not in derivs.values():
            parts = split_glued(val, states)
            if len(parts) > 1 and notes is not None:
                note = f"Read '{val}' as {'·'.join(parts)}."
                if note not in notes:
                    notes.append(note)
            toks += [("id", w) for w in parts]
            continue
        toks.append((kind, val))
    out = []
    for k, (kind, val) in enumerate(toks):
        if k:
            pk, pv = toks[k - 1]
            left = pk == "num" or (pk == "id" and pv not in FUNCS) or pv == ")"
            right = kind in ("num", "id") or val == "("
            if left and right:
                out.append("*")
        out.append(val)
    return "".join(out).replace("**", "^")


def read_equations(text: str) -> ReadSystem:
    """States, equations and parameters from free-form text. Raises SystemParseError with a plain message."""
    s = normalise(text)
    lines = []
    for raw in re.split(r"[\n;]+", s):
        raw = raw.strip().rstrip(",.")
        if not raw:
            continue
        if raw.count("=") > 1:              # several equations on one line, separated by commas
            lines += [p.strip() for p in re.split(r",(?=[^,=]*=)", raw) if p.strip()]
        else:
            lines.append(raw)
    if not lines:
        raise SystemParseError("Write at least one equation, for example  x' = -x + mu*y.")
    eqs, notes, order = [], [], {}
    for line in lines:
        if "=" not in line:
            raise SystemParseError(f"'{line}' has no '=' sign.")
        lhs, rhs = line.split("=", 1)
        name, k = _lhs(lhs)
        if k > 2:
            raise SystemParseError(f"{name} has a derivative of order {k}; write it as first- or second-order equations.")
        if name in order:
            raise SystemParseError(f"{name} has more than one equation.")
        order[name] = k
        eqs.append((name, k, _derivative_refs(rhs)))
    names = [n for n, _, _ in eqs]
    derivs, states = {}, []
    for name, k, _ in eqs:
        states.append(name)
        if k == 2:
            v = "v" if "v" not in names and "v" not in derivs.values() and sum(o == 2 for o in order.values()) == 1 \
                else f"v_{name}"
            derivs[name] = v
            states.append(v)
            notes.append(f"{name}'' was written as two first-order equations: {name}' = {v} and {v}' = …")
    equations = {}
    all_states = set(states)
    for name, k, rhs in eqs:
        body = _implicit_products(rhs, derivs, all_states, notes)
        if not body.strip():
            raise SystemParseError(f"The equation for {name} has no right-hand side.")
        if k == 2:
            equations[name] = derivs[name]
            equations[derivs[name]] = body
        else:
            equations[name] = body
    idents = []
    for body in equations.values():
        for t in re.findall(r"(?<![0-9.])[A-Za-z_][A-Za-z0-9_]*", body):
            if t not in states and t not in FUNCS and t not in CONSTS and t not in idents:
                idents.append(t)
    if "t" in idents:
        raise SystemParseError("The equations depend on time t (forcing). NLD-Lab handles autonomous systems: for "
                               "periodic forcing cos(omega*t), add a phase state  theta' = omega  and write cos(theta).")
    return ReadSystem(states, equations, idents, notes)

"""First Lyapunov coefficient at a Hopf point.

Uses the invariant formula from Kuznetsov, *Elements of Applied Bifurcation
Theory* (3rd ed., eq. 3.20), with exact second and third derivatives from SymPy:

    l1 = 1/(2 w) Re[ <p, C(q,q,qb)> - 2 <p, B(q, A^-1 B(q,qb))>
                     + <p, B(qb, (2iw I - A)^-1 B(q,q))> ]

with A q = i w q, A^T p = -i w p, <q, q> = 1 and <p, q> = 1.
l1 < 0: supercritical (a stable cycle is born). l1 > 0: subcritical.
Only the sign is convention-free; the magnitude depends on the eigenvector
normalisation (for the planar normal form with cubic coefficient a, l1 = 2a/w).
"""
from __future__ import annotations

import numpy as np

from ..systems.system import ODESystem, ParamsLike


def first_lyapunov_coefficient(system: ODESystem, x, params: ParamsLike = None) -> tuple[float, float]:
    """Return (l1, omega) at a Hopf equilibrium ``x``.

    For a discrete map u + dt*g (``system.discrete``), the point is a
    Neimark-Sacker bifurcation; see :func:`neimark_sacker_coefficient`.
    """
    if getattr(system, "discrete", False):
        return neimark_sacker_coefficient(system, x, params)
    x = np.asarray(x, dtype=float)
    A = system.jac(x, params)
    ev, V = np.linalg.eig(A)
    # The Hopf pair: eigenvalue with positive imaginary part closest to the imaginary axis.
    candidates = [i for i in range(len(ev)) if ev[i].imag > 1e-10]
    if not candidates:
        raise ValueError("No complex eigenvalue pair at this point: not a Hopf point.")
    i = min(candidates, key=lambda k: abs(ev[k].real))
    omega = float(ev[i].imag)
    q = V[:, i] / np.linalg.norm(V[:, i])

    evT, W = np.linalg.eig(A.T)
    j = int(np.argmin(np.abs(evT - (-1j * omega))))
    p = W[:, j]
    p = p / np.conj(np.vdot(p, q))  # now vdot(p, q) = conj(p) . q = 1

    qb = np.conj(q)
    n = A.shape[0]
    Bqqb = system.B(x, params, q, qb)
    Bqq = system.B(x, params, q, q)
    term1 = np.vdot(p, system.C(x, params, q, q, qb))
    term2 = np.vdot(p, system.B(x, params, q, np.linalg.solve(A, Bqqb)))
    term3 = np.vdot(p, system.B(x, params, qb, np.linalg.solve(2j * omega * np.eye(n) - A, Bqq)))
    l1 = float(np.real(term1 - 2 * term2 + term3) / (2 * omega))
    return l1, omega


def hopf_type(l1: float, tol: float = 1e-8) -> str:
    if abs(l1) <= tol:
        return "degenerate"
    return "supercritical" if l1 < 0 else "subcritical"


def neimark_sacker_coefficient(system, x, params=None) -> tuple[float, float]:
    """Criticality of a Neimark-Sacker point of the map F(u) = u + dt*g(u).

    Kuznetsov (3rd ed., eq. 4.23):
        d = 1/2 Re{ e^{-i th} [ <p, C(q,q,qb)> + 2 <p, B(q, (I - A)^-1 B(q,qb))>
                               + <p, B(qb, (e^{2i th} I - A)^-1 B(q,q))> ] }
    with A = I + dt*J, B_F = dt*B_g, C_F = dt*C_g, A q = e^{i th} q, A^T p = e^{-i th} p.
    Returns (l1, omega) with l1 = d / th, which matches the flow's l1 as dt -> 0,
    and omega = th / dt. d < 0: supercritical.
    """
    x = np.asarray(x, dtype=float)
    dt = system.dt
    n = system.n
    A = np.eye(n) + dt * system.jac(x, params)
    ev, V = np.linalg.eig(A)
    cand = [i for i in range(n) if ev[i].imag > 1e-12]
    if not cand:
        raise ValueError("No complex multiplier pair: not a Neimark-Sacker point.")
    i = min(cand, key=lambda k: abs(abs(ev[k]) - 1))
    mu = ev[i] / abs(ev[i])                    # project onto the unit circle
    th = float(np.angle(mu))
    q = V[:, i] / np.linalg.norm(V[:, i])
    evT, W = np.linalg.eig(A.T)
    j = int(np.argmin(np.abs(evT - np.conj(mu))))
    p = W[:, j]
    p = p / np.conj(np.vdot(p, q))
    qb = np.conj(q)
    B = lambda u, v: dt * system.B(x, params, u, v)
    C = lambda u, v, w: dt * system.C(x, params, u, v, w)
    I = np.eye(n)
    t1 = np.vdot(p, C(q, q, qb))
    t2 = np.vdot(p, B(q, np.linalg.solve(I - A, B(q, qb))))
    t3 = np.vdot(p, B(qb, np.linalg.solve(mu**2 * I - A, B(q, q))))
    d = 0.5 * float(np.real(np.conj(mu) * (t1 + 2 * t2 + t3)))
    return d / th, th / dt

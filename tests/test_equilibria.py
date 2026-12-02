import numpy as np
import sympy as sp

from nldlab import get_system
from nldlab.analysis import classify, find_equilibria, symbolic_summary


def test_classify():
    assert classify(np.array([-1.0, -2.0])) == ("stable node", True)
    assert classify(np.array([-1 + 2j, -1 - 2j])) == ("stable focus", True)
    assert classify(np.array([1.0, -2.0])) == ("saddle", False)
    assert classify(np.array([1 + 1j, 1 - 1j])) == ("unstable focus", False)
    assert classify(np.array([0.0, -1.0]))[0] == "non-hyperbolic"


def test_brusselator_equilibrium():
    s = get_system("brusselator")
    eqs = find_equilibria(s, {"A": 1.0, "B": 1.5})
    assert len(eqs) == 1
    assert np.allclose(eqs[0].x, [1.0, 1.5])
    assert eqs[0].stable


def test_lorenz_three_equilibria():
    s = get_system("lorenz")
    eqs = find_equilibria(s, {"rho": 10.0})
    assert len(eqs) == 3
    c = np.sqrt(8 / 3 * 9)
    assert any(np.allclose(e.x, [c, c, 9.0]) for e in eqs)


def test_symbolic_summary_van_der_pol():
    s = get_system("vdp_bautin")
    out = symbolic_summary(s)
    assert out["equilibria"] is not None and len(out["equilibria"]) == 1
    eq = out["equilibria"][0]
    lam = sp.Symbol("lam", real=True)
    w0 = sp.Symbol("w0", real=True)
    assert sp.simplify(eq["trace"] - lam) == 0          # Hopf where lam = 0
    assert sp.simplify(eq["det"] - w0**2) == 0

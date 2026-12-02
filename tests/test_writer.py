"""Writing a system in free form, and the suggested parameter ranges and region."""
import pytest

from nldlab import get_system
from nldlab.systems import ODESystem
from nldlab.systems.freeform import read_equations
from nldlab.systems.parser import SystemParseError
from nldlab.systems.suggest import suggest_ranges, suggest_region


@pytest.mark.parametrize("text, states, params, check", [
    ("x' = y\ny' = mu (1 - x^2) y - x", ["x", "y"], ["mu"], {"y": "mu*(1-x^2)*y-x"}),
    ("dx/dt = sigma(y - x)\ndy/dt = x(rho - z) - y\ndz/dt = xy - beta z", ["x", "y", "z"], ["sigma", "rho", "beta"],
     {"z": "x*y-beta*z"}),
    ("ẋ = y; ẏ = −w0²x + y(λ + μx² − x⁴)", ["x", "y"], ["w0", "lam", "mu"], {"y": "-w0^2*x+y*(lam+mu*x^2-x^4)"}),
    (r"\dot{x} = y, \dot{y} = -\omega^2 x + y\left(\lambda + \mu x^{2}\right)", ["x", "y"], ["omega", "lam", "mu"], {}),
    (r"\frac{dx}{dt} = a - (b+1)x + x^2 y \\ \frac{dy}{dt} = bx - x^2 y", ["x", "y"], ["a", "b"], {"y": "b*x-x^2*y"}),
    ("x'' = -delta x' - alpha x - beta x^3", ["x", "v"], ["delta", "alpha", "beta"], {"x": "v"}),
    ("xdot = -x + 1e-3 y\nydot = x - 2.5e2*y", ["x", "y"], [], {"x": "-x+1e-3*y"}),
])
def test_read_equations(text, states, params, check):
    r = read_equations(text)
    assert r.states == states and r.params == params
    for k, v in check.items():
        assert r.equations[k] == v
    ODESystem("t", r.states, {p: 1.0 for p in r.params}, r.equations)     # passes the strict parser


@pytest.mark.parametrize("text, msg", [("x' = x cos(t)", "time t"), ("x' = y\ny = 3", "not a derivative"),
                                       ("x' = 1\nx' = 2", "more than one"), ("x = ", "not a derivative")])
def test_read_errors(text, msg):
    with pytest.raises(SystemParseError, match=msg):
        read_equations(text)


def test_suggested_ranges_contain_the_bifurcations():
    rg = suggest_ranges(get_system("vdp_bautin"))
    lo, hi = rg["lam"]["range"]
    assert lo < 0 < hi and rg["lam"]["changes"] == [0.0] and rg["lam"]["source"] == "exact"   # Hopf, trace J = lam
    assert "trace J = lam" in rg["lam"]["reason"]
    mlo, mhi = rg["mu"]["range"]
    assert mlo < 0 < mhi and "Lyapunov" in rg["mu"]["reason"]       # the Bautin point at mu = 0
    lz = suggest_ranges(get_system("lorenz"))["rho"]
    assert any(abs(c - 1) < 0.05 for c in lz["changes"]) and any(23 < c < 26 for c in lz["changes"])
    assert lz["range"][0] >= 0                                     # rho stays positive


def test_suggested_region_covers_the_dynamics():
    s = get_system("lorenz")
    reg = suggest_region(s, {"rho": (0.5, 30.0)})
    assert reg["z"][1] > 40 and reg["x"][0] < -15 and reg["x"][1] > 15


def test_critical_values_from_the_exact_analysis():
    from nldlab.analysis.critical import critical_values
    c = {(x.param, x.kind): x.value for x in critical_values(get_system("lorenz"))["criticals"]}
    assert abs(c[("rho", "fold or branch point")] - 1) < 1e-9
    assert abs(c[("rho", "Hopf")] - 24.7368) < 1e-3                 # sigma (sigma + beta + 3) / (sigma - beta - 1)
    assert ("sigma", "fold or branch point") not in c               # sigma = 0 freezes x: degenerate, left out
    b = {(x.param, x.kind): x.value for x in critical_values(get_system("brusselator"))["criticals"]}
    assert abs(b[("B", "Hopf")] - 2.0) < 1e-9                       # B = 1 + A^2

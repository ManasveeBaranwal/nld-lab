import numpy as np
import pytest

from nldlab import get_system
from nldlab.analysis import bifurcation_diagram_1d, first_lyapunov_coefficient


def only(diagram, kind):
    pts = diagram.points(kind)
    assert len(pts) >= 1, f"no {kind} found: {diagram.summary()}"
    return pts


def test_saddle_node_fold():
    d = bifurcation_diagram_1d(get_system("saddle_node"), "r")
    (lp,) = only(d, "LP")
    assert abs(lp.p) < 1e-8 and abs(lp.x[0]) < 1e-6
    assert len(d.branches) == 1


@pytest.mark.parametrize("name", ["pitchfork", "transcritical"])
def test_branch_points(name):
    d = bifurcation_diagram_1d(get_system(name), "r")
    bps = only(d, "BP")
    assert any(abs(b.p) < 1e-8 for b in bps)
    assert not d.points("LP")
    assert len(d.branches) == 2


@pytest.mark.parametrize("a", [-1.0, 0.5])
def test_hopf_normal_form_l1(a):
    s = get_system("hopf_normal_form", a=a, omega=2.0)
    d = bifurcation_diagram_1d(s, "mu")
    (h,) = only(d, "H")
    assert abs(h.p) < 1e-8
    assert np.isclose(h.data["omega"], 2.0)
    assert np.isclose(h.data["l1"], 2 * a / 2.0, rtol=1e-6)
    assert h.data["type"] == ("supercritical" if a < 0 else "subcritical")


def test_brusselator_hopf():
    for A in (0.8, 1.0, 1.2):
        d = bifurcation_diagram_1d(get_system("brusselator"), "B", params={"A": A})
        (h,) = only(d, "H")
        assert np.isclose(h.p, 1 + A**2, atol=1e-8)
        assert np.allclose(h.x, [A, (1 + A**2) / A], atol=1e-7)


def test_lorenz_pitchfork_and_subcritical_hopf():
    d = bifurcation_diagram_1d(get_system("lorenz"), "rho")
    assert any(abs(b.p - 1.0) < 1e-7 for b in only(d, "BP"))
    hs = only(d, "H")
    sigma, beta = 10.0, 8.0 / 3.0
    rho_h = sigma * (sigma + beta + 3) / (sigma - beta - 1)
    assert len(hs) == 2
    for h in hs:
        assert np.isclose(h.p, rho_h, rtol=1e-8)
        assert h.data["type"] == "subcritical"


@pytest.mark.parametrize(
    "name, params, expected",
    [
        ("van_der_pol", None, "supercritical"),
        ("vdp_subcritical", None, "subcritical"),
        ("vdp_bautin", {"mu": 2.0}, "subcritical"),
        ("vdp_bautin", {"mu": -0.5}, "supercritical"),
    ],
)
def test_van_der_pol_family_hopf(name, params, expected):
    d = bifurcation_diagram_1d(get_system(name), "lam", params=params)
    (h,) = only(d, "H")
    assert abs(h.p) < 1e-8
    assert np.isclose(h.data["omega"], 5.1)
    assert h.data["type"] == expected


def test_bogdanov_takens_slice():
    d = bifurcation_diagram_1d(get_system("bogdanov_takens"), "b1", params={"b2": -1.0})
    (lp,) = only(d, "LP")
    assert np.isclose(lp.p, 0.25, atol=1e-8) and np.allclose(lp.x, [0.5, 0.0], atol=1e-6)
    (h,) = only(d, "H")
    assert abs(h.p) < 1e-8


def test_l1_matches_direct_formula():
    s = get_system("vdp_bautin")
    l1_pos, _ = first_lyapunov_coefficient(s, [0, 0], {"lam": 0.0, "mu": 1.0})
    l1_neg, _ = first_lyapunov_coefficient(s, [0, 0], {"lam": 0.0, "mu": -1.0})
    assert l1_pos > 0 > l1_neg
    assert np.isclose(l1_pos, -l1_neg)  # l1 is linear in mu at lam = 0

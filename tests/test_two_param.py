import numpy as np

from nldlab import ODESystem, get_system
from nldlab.analysis import two_parameter_scan


def codim2(result, kind):
    pts = [c for c in result.codim2 if c.kind == kind]
    assert pts, result.summary()
    return pts


def test_bautin_point_van_der_pol_off_grid():
    # mu samples deliberately avoid 0, so the point must be found by bisection.
    r = two_parameter_scan(get_system("vdp_bautin"), "lam", "mu", p2_values=np.linspace(-0.93, 1.9, 6))
    (gh,) = codim2(r, "GH")
    assert abs(gh.p1) < 1e-8 and abs(gh.p2) < 1e-6
    assert not gh.approx


def test_bautin_point_on_grid():
    r = two_parameter_scan(get_system("bautin_normal_form"), "b1", "b2", n2=7)
    (gh,) = codim2(r, "GH")
    assert abs(gh.p1) < 1e-8 and abs(gh.p2) < 1e-8


def test_bogdanov_takens_point_off_grid():
    r = two_parameter_scan(get_system("bogdanov_takens"), "b1", "b2", p2_values=np.linspace(-1.3, 1.1, 7))
    (bt,) = codim2(r, "BT")
    assert abs(bt.p1) < 1e-6 and abs(bt.p2) < 1e-4
    lp = r.curve("LP")
    assert np.allclose(lp["p1"], lp["p2"] ** 2 / 4, atol=1e-7)


def test_cusp_point():
    cusp = ODESystem("cusp", ["x"], {"a": 0.0, "b": 1.0}, ["a + b*x - x**3"],
                     param_ranges={"a": (-1, 1), "b": (-0.5, 1.5)}, region={"x": (-2, 2)})
    r = two_parameter_scan(cusp, "a", "b", n2=9)
    (cp,) = codim2(r, "CP")
    assert abs(cp.p1) < 1e-6 and abs(cp.p2) < 1e-6
    lp = r.curve("LP")
    assert np.allclose(np.abs(lp["p1"]), 2 * (lp["p2"] / 3) ** 1.5, atol=1e-7)

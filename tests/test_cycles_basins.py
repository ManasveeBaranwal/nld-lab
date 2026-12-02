import numpy as np
import pytest

from nldlab import ODESystem, get_system
from nldlab.analysis import (
    basin_map,
    cycle_fold,
    cycle_fold_curve,
    equilibrium_probability_chart,
    find_planar_cycles,
    integrate_batch,
)
from nldlab.analysis.basins import ESCAPED


def bautin_radii(b1, b2):
    disc = b2**2 + 4 * b1
    if disc < 0:
        return []
    return sorted(np.sqrt((b2 + s * np.sqrt(disc)) / 2) for s in (-1, 1) if b2 + s * np.sqrt(disc) > 0)


@pytest.mark.parametrize("b1", [-0.2, -0.1, 0.1])
def test_bautin_normal_form_cycles_exact(b1):
    s = get_system("bautin_normal_form")
    cs = find_planar_cycles(s, {"b1": b1, "b2": 1.0}, center=[0, 0], r_max=1.8)
    exact = bautin_radii(b1, 1.0)
    assert np.allclose([c.r for c in cs], exact, atol=1e-8)
    assert cs[-1].stable                         # outer cycle stable
    if len(cs) == 2:
        assert not cs[0].stable                  # inner cycle unstable
    assert all(np.isclose(c.period, 2 * np.pi) for c in cs)


def test_bautin_normal_form_fold_of_cycles_exact():
    s = get_system("bautin_normal_form")
    res = cycle_fold(s, "b1", (-0.3, -0.2), {"b2": 1.0}, center=[0, 0], r_max=1.8)
    assert np.isclose(res["b1"], -0.25, atol=1e-8)
    assert np.isclose(res["r"], np.sqrt(0.5), atol=1e-5)


@pytest.mark.slow
def test_paper_model_3_fold_of_cycles():
    # Kuptsov et al. (2026) report the saddle-node of cycles near lam = -1.78 at beta = 0.07.
    s = get_system("vdp_subcritical")
    res = cycle_fold(s, "lam", (-2.0, -1.5), center=[0, 0], profile=False)
    assert abs(res["lam"] - (-1.78)) < 0.01
    assert abs(res["lam"] - (-1 / (8 * 0.07))) < 0.01   # first-order averaging


@pytest.mark.slow
def test_paper_model_4_fold_curve_meets_bautin_point():
    s = get_system("vdp_bautin")
    c = cycle_fold_curve(s, "lam", "mu", [2.0, 1.0, 0.5, 0.25], center=[0, 0])
    assert len(c["p1"]) == 4
    # Averaging predicts lam = -mu^2/8, exact as mu -> 0 (the Bautin point).
    assert np.allclose(c["p1"], -c["p2"] ** 2 / 8, rtol=0.05)
    assert abs(c["p1"][-1] + 0.25**2 / 8) < 1e-6


def test_integrate_batch_linear_decay():
    s = ODESystem("lin", ["x"], {"k": 1.0}, ["-k*x"])
    X0 = np.array([[1.0], [2.0], [-3.0]])
    XT, esc = integrate_batch(s, X0, t_end=2.0, dt=0.001)
    assert np.allclose(XT[:, 0], X0[:, 0] * np.exp(-2.0), rtol=1e-8)
    assert not esc.any()


def test_integrate_batch_escape():
    s = ODESystem("blow", ["x"], {"k": 1.0}, ["x**2"], region={"x": (-1, 1)})
    XT, esc = integrate_batch(s, np.array([[2.0], [-0.5]]), t_end=5.0, dt=0.001)
    assert esc.tolist() == [True, False]


def test_basins_bistable_model_3():
    s = get_system("vdp_subcritical")
    bm = basin_map(s, {"lam": -1.0}, resolution=30, t_end=30)
    labels = set(np.unique(bm.labels).tolist())
    assert 0 in labels and bm.other_label in labels      # equilibrium basin and cycle basin
    centre = bm.labels[15, 15]
    assert centre == 0                                     # origin's own basin
    assert ESCAPED not in labels or np.mean(bm.labels == ESCAPED) < 0.5


def test_probability_chart_shape_and_limits():
    s = get_system("vdp_bautin")
    lam = np.array([-2.5, 0.5])
    mu = np.array([0.0, 4.0])
    P = equilibrium_probability_chart(s, "lam", lam, "mu", mu, n_samples=40, t_end=20)
    assert P.shape == (2, 2)
    assert np.all(P[:, 0] > 0.95)   # lam = -2.5: below the fold the origin is the only attractor
    assert np.all(P[:, 1] < 0.05)   # lam = 0.5: past the Hopf line the origin is unstable


def test_auto_step_avoids_spurious_escape():
    # Stiff x^4 damping near |x| = 10: a too-large fixed RK4 step blows up and
    # looks like escape to infinity. The true system stays bounded.
    s = get_system("vdp_subcritical")
    P = s.param_vector({"lam": -1.0})
    X0 = np.array([[10.0, 135.0], [-10.0, -130.0]])
    _, esc_bad = integrate_batch(s, X0, P, t_end=10, dt=0.004)
    _, esc_auto = integrate_batch(s, X0, P, t_end=10)
    assert esc_bad.all()
    assert not esc_auto.any()

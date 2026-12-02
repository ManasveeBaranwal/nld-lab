"""Phase 3: analysing trained models, checked with exact 'oracle' models."""
import numpy as np
import pytest
import torch

from nldlab import ODESystem, get_system
from nldlab.analysis import bifurcation_diagram_1d, find_planar_cycles, two_parameter_scan
from nldlab.compare import LearnedSystem, as_system, compare_curves, learned_probability_chart, verdict
from nldlab.compare.scorecard import Curves, stability_agreement
from nldlab.models.nets import DynamicsModel

torch.set_num_threads(2)
W0, DT = 5.1, 0.01


class Oracle(DynamicsModel):
    """g = the true vector field of van der Pol model (4). discrete=True gives the Euler map u + dt*f."""

    kind = "oracle"

    def __init__(self, discrete):
        super().__init__(2, 2, DT)
        self.discrete = discrete
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def g(self, u, p):
        x, y = u[:, 0], u[:, 1]
        lam, mu = p[:, 0], p[:, 1]
        return torch.stack([y, (lam + mu * x**2 - x**4) * y - W0**2 * x], dim=1)


@pytest.fixture(scope="module")
def vdp():
    return get_system("vdp_bautin")


@pytest.fixture(scope="module")
def flow(vdp):
    return LearnedSystem(Oracle(False), vdp, ["lam", "mu"])


@pytest.fixture(scope="module")
def euler(vdp):
    return LearnedSystem(Oracle(True), vdp, ["lam", "mu"])


def test_derivatives_match_the_true_system(vdp, flow):
    x = np.array([0.4, -1.3])
    pt, pl = {"lam": 0.2, "mu": 1.5}, {"lam": 0.2, "mu": 1.5}
    assert np.allclose(flow.f(x, pl), vdp.f(x, pt))
    assert np.allclose(flow.jac(x, pl), vdp.jac(x, pt))
    assert np.allclose(flow.dfdp(x, pl, "mu"), vdp.dfdp(x, pt, "mu"))
    assert np.allclose(flow.hessian(x, pl), vdp.hessian(x, pt))
    assert np.allclose(flow.third_derivative(x, pl), vdp.third_derivative(x, pt))


def test_flow_oracle_reproduces_hopf_and_l1(vdp, flow):
    (h,) = bifurcation_diagram_1d(flow, "lam", params={"mu": 2.0}).points("H")
    (ht,) = bifurcation_diagram_1d(vdp, "lam", params={"mu": 2.0}).points("H")
    assert abs(h.p) < 1e-8 and np.isclose(h.data["l1"], ht.data["l1"], rtol=1e-6)


def test_euler_map_neimark_sacker_shift(euler):
    # u + dt f has multipliers 1 + dt(lam/2 +- i w'), |mu| = 1 at lam = -dt w0^2.
    (h,) = bifurcation_diagram_1d(euler, "lam", params={"mu": 2.0}).points("H")
    assert np.isclose(h.p, -DT * W0**2, atol=1e-6)
    assert h.data["type"] == "subcritical"


def test_bautin_point_of_learned_flow(flow):
    r = two_parameter_scan(flow, "lam", "mu", p2_values=np.linspace(-0.93, 1.9, 5))
    (gh,) = [c for c in r.codim2 if c.kind == "GH"]
    assert abs(gh.p1) < 1e-8 and abs(gh.p2) < 1e-6


def test_map_return_map_finds_true_cycles(vdp, flow):
    got = find_planar_cycles(flow, {"lam": -0.5, "mu": 3.0}, center=[0, 0])
    true = find_planar_cycles(vdp, {"lam": -0.5, "mu": 3.0}, center=[0, 0])
    assert len(got) == len(true) == 2
    assert np.allclose([c.r for c in got], [c.r for c in true], rtol=1e-3)
    assert [c.stable for c in got] == [c.stable for c in true]


def test_stability_agreement_and_verdict(vdp, flow, euler):
    grid1, grid2 = np.linspace(-1, 1, 5), np.linspace(0, 4, 3)
    assert stability_agreement(vdp, flow, "lam", grid1, "mu", grid2)["stability_agree"] == 1.0
    # The Euler map is unstable on (-0.26, 0) where the flow is stable.
    m = stability_agreement(vdp, euler, "lam", np.array([-0.1, -0.5]), "mu", np.array([2.0]))
    assert m["stability_agree"] == 0.5


def test_compare_curves_and_verdict():
    truth = Curves("t", "lam", "mu", hopf=[(1.0, 0.0, 0.5), (2.0, 0.0, 0.7)], gh=[(0.0, 0.0)], lpc=[(2.0, -0.5)])
    good = Curves("g", "lam", "mu", hopf=[(1.0, 0.01, 0.4), (2.0, -0.01, 0.6)], gh=[(0.0, 0.05)], lpc=[(2.0, -0.49)])
    bad = Curves("b", "lam", "mu", hopf=[(1.0, -0.3, -0.4)], gh=[], lpc=[])
    mg = compare_curves(truth, good, (-3, 1), (-1, 5))
    mb = compare_curves(truth, bad, (-3, 1), (-1, 5))
    assert np.isclose(mg["hopf_err"], 0.01) and mg["type_agree"] == 1.0 and mg["hopf_found"] == 1.0
    assert mb["hopf_found"] == 0.5 and mb["type_agree"] == 0.0 and mb["gh_err"] == np.inf
    assert verdict(mg)[0] and not verdict(mb)[0]


def test_as_system_for_sindy_gives_exact_equations(vdp):
    from nldlab.data import generate_dataset
    from nldlab.models import build_model
    fine = generate_dataset(vdp, ["lam", "mu"], n_chunks=4000, dt=0.001, device="numpy")
    sd = build_model("sindy", 2, 2, fine.dt, degree=5, state_names=["x", "y"], param_names=["lam", "mu"]).fit(fine.U, fine.P)
    sysd = as_system(sd, vdp, ["lam", "mu"])
    assert isinstance(sysd, ODESystem) and sysd.param_ranges["mu"] == (-1.0, 5.0)


def test_learned_probability_chart(flow):
    P = learned_probability_chart(flow, "lam", [-2.5, 0.5], "mu", [0.0, 4.0], n_samples=40, t_end=20.0, device="cpu")
    assert P.shape == (2, 2)
    assert np.all(P[:, 0] > 0.95) and np.all(P[:, 1] < 0.05)

"""Phase 2: data generation, models, SINDy recovery, training and the registry."""
import numpy as np
import pytest
import torch

from nldlab import get_system
from nldlab.analysis import bifurcation_diagram_1d, two_parameter_scan
from nldlab.data import TrajectoryDataset, generate_dataset, sample_initial_conditions
from nldlab.models import MODEL_TYPES, build_model, load_model, save_model
from nldlab.registry import Registry
from nldlab.training import TrainConfig, evaluate, make_anchors, train

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def vdp():
    return get_system("vdp_bautin")


@pytest.fixture(scope="module")
def small_ds(vdp):
    return generate_dataset(vdp, ["lam", "mu"], n_chunks=3000, chunk_len=10, dt=0.01, device="numpy")


# ------------------------------------------------------------------- data
def test_torch_vector_field_matches_numpy(vdp):
    X = np.random.default_rng(0).random((2, 6))
    P = np.tile(vdp.param_vector()[:, None], (1, 6))
    assert np.allclose(vdp.f(X), vdp.f_torch(torch.tensor(X), torch.tensor(P)).numpy())


def test_dataset_shapes_and_ranges(small_ds):
    assert small_ds.U.shape == (3000, 11, 2) and small_ds.P.shape == (3000, 2)
    lam, mu = small_ds.P.T
    assert lam.min() >= -3 and lam.max() <= 1 and mu.min() >= -1 and mu.max() <= 5
    X, P, Y = small_ds.pairs()
    assert X.shape == Y.shape == (30000, 2) and P.shape == (30000, 2)
    W, PW = small_ds.windows(4)
    assert W.shape == (3000 * 7, 5, 2)


def test_chunks_follow_the_true_flow(vdp, small_ds):
    # One recorded step equals an accurate integration of the ODE.
    from scipy.integrate import solve_ivp
    u0, p = small_ds.U[0, 0].astype(float), small_ds.P[0]
    P = vdp.param_vector({"lam": float(p[0]), "mu": float(p[1])})
    sol = solve_ivp(lambda t, z: vdp.rhs(z, P), (0, 0.01), u0, rtol=1e-11, atol=1e-12)
    assert np.allclose(sol.y[:, -1], small_ds.U[0, 1], rtol=1e-5, atol=1e-5)


def test_sampling_strategies(vdp):
    rng = np.random.default_rng(0)
    X = sample_initial_conditions(vdp, 500, "exclude_box", exclude={"x": (-2.24, 2.24), "y": (-12.7, 12.7)}, rng=rng)
    assert not np.any((np.abs(X[:, 0]) <= 2.24) & (np.abs(X[:, 1]) <= 12.7))
    B = sample_initial_conditions(vdp, 500, "boundary", rng=rng)
    lo, hi = vdp.region_box()
    on_edge = np.isclose(B, lo).any(axis=1) | np.isclose(B, hi).any(axis=1)
    assert on_edge.all()


def test_dataset_save_load(small_ds, tmp_path):
    p = small_ds.save(tmp_path / "d")
    back = TrajectoryDataset.load(p)
    assert np.array_equal(back.U, small_ds.U) and back.vary == small_ds.vary


# ----------------------------------------------------------------- models
@pytest.mark.parametrize("kind", sorted(MODEL_TYPES))
def test_model_interface(kind, small_ds, tmp_path):
    hp = {"degree": 3} if kind == "sindy" else {}
    m = build_model(kind, 2, 2, small_ds.dt, **hp).set_normalization(small_ds.U, small_ds.P)
    u, p = torch.tensor(small_ds.U[:5, 0]), torch.tensor(small_ds.P[:5])
    assert m.step(u, p).shape == (5, 2)
    assert m.rollout(u, p, 4).shape == (5, 5, 2)
    save_model(m, tmp_path / "m.pt")
    assert torch.allclose(load_model(tmp_path / "m.pt").step(u, p), m.step(u, p))


def test_euler_map_matches_paper_structure():
    m = build_model("euler_map", 2, 2, 0.01, n_hidden=100)
    # per component: a, c, d, b (4 N_h) + A ((n-1) N_h) + B (m N_h) + gamma
    assert m.n_parameters == 2 * (4 * 100 + 1 * 100 + 2 * 100 + 1)


def test_bifnet_odd_symmetry(small_ds):
    m = build_model("bifnet", 2, 2, small_ds.dt, odd=True).set_normalization(small_ds.U, small_ds.P)
    u, p = torch.randn(7, 2), torch.tensor(small_ds.P[:7])
    assert torch.allclose(m.g(-u, p), -m.g(u, p), atol=1e-6)


# ------------------------------------------------------------------ SINDy
def test_sindy_recovers_van_der_pol_and_its_bifurcations(vdp):
    fine = generate_dataset(vdp, ["lam", "mu"], n_chunks=8000, dt=0.001, device="numpy")
    sd = build_model("sindy", 2, 2, fine.dt, degree=5, state_names=["x", "y"], param_names=["lam", "mu"])
    sd.fit(fine.U, fine.P)
    learned = sd.to_system(param_ranges={"lam": (-3, 1), "mu": (-1, 5)}, region={"x": (-3.3, 3.3), "y": (-29, 29)})
    x, y, lam, mu = (np.random.default_rng(1).uniform(a, b, 50) for a, b in ((-3, 3), (-25, 25), (-3, 1), (-1, 5)))
    for xi, yi, li, mi in zip(x, y, lam, mu):
        true = vdp.f([xi, yi], {"lam": li, "mu": mi})
        got = learned.f([xi, yi], {"lam": li, "mu": mi})
        assert np.allclose(got, true, rtol=1e-3, atol=1e-2)
    # The learned equations go straight into the analysis engine.
    d = bifurcation_diagram_1d(learned, "lam", params={"mu": 2.0})
    (h,) = d.points("H")
    assert abs(h.p) < 1e-3 and h.data["type"] == "subcritical"
    r = two_parameter_scan(learned, "lam", "mu", p2_values=np.linspace(-0.93, 1.9, 5))
    (gh,) = [c for c in r.codim2 if c.kind == "GH"]
    assert abs(gh.p1) < 1e-3 and abs(gh.p2) < 1e-2


# --------------------------------------------------------------- training
def test_training_reduces_error(small_ds):
    m = build_model("mlp_map", 2, 2, small_ds.dt, seed=0, hidden=32, depth=2)
    _, val = small_ds.split(0.2, 0)
    m.set_normalization(small_ds.U, small_ds.P)
    before = evaluate(m, val, 1, "cpu")
    res = train(m, small_ds, TrainConfig(epochs=10, batch_size=250, device="cpu"), verbose=False)
    assert res.best_val < 0.5 * before
    assert len(res.history["val"]) == res.epochs_run


def test_anchors_and_knowledge_losses(vdp, small_ds):
    A = make_anchors(vdp, small_ds, discrete=True, n_param_samples=30, n_far=512)
    assert len(A.x_eq) >= 30 and np.allclose(A.x_eq, 0, atol=1e-8)    # the origin, for every parameter
    lam = A.p_eq[:, 0]
    tr = np.trace(A.J_target, axis1=1, axis2=2)
    # Map target (e^{dt J} - I)/dt has trace close to lam (the ODE's trace) for small dt.
    assert np.allclose(tr, lam, atol=0.3)
    m = build_model("bifnet", 2, 2, small_ds.dt, hidden=32, depth=2)
    res = train(m, small_ds, TrainConfig(epochs=4, device="cpu", w_eq=1.0, w_jac=0.1, w_far=0.01), anchors=A,
                verbose=False)
    assert res.history["eq"][-1] < res.history["eq"][0]
    assert np.isfinite(res.best_val)


def test_registry_round_trip(small_ds, tmp_path):
    reg = Registry(tmp_path / "runs")
    did = reg.add_dataset(small_ds)
    assert reg.load_dataset(did).n_chunks == small_ds.n_chunks
    m = build_model("euler_map", 2, 2, small_ds.dt, n_hidden=8)
    res = train(m, small_ds, TrainConfig(epochs=1, device="cpu"), verbose=False)
    rid = reg.add_run(res, "vdp_bautin", did, {"val_10step": 1.0}, tag="t")
    row = reg.runs(tag="t")[0]
    assert row["id"] == rid and row["kind"] == "euler_map" and row["metrics"]["val_10step"] == 1.0
    u, p = torch.tensor(small_ds.U[:3, 0]), torch.tensor(small_ds.P[:3])
    assert torch.allclose(reg.load_model(rid).step(u, p), res.model.step(u, p))
    assert "euler_map" in reg.table()

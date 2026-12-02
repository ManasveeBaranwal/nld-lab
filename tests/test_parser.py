import numpy as np
import pytest

from nldlab import ODESystem, SystemParseError, get_system, list_systems


def test_parses_powers_functions_and_numbers():
    s = ODESystem("t", ["x"], {"k": 2.0}, ["k*x^2 + 1e-3*sin(x) - 2.5E2"])
    assert np.isclose(s.f([1.0])[0], 2.0 + 1e-3 * np.sin(1.0) - 250.0)


def test_dict_equations_and_vectorised_evaluation():
    s = ODESystem("t", ["x", "y"], {"a": 1.0}, {"y": "-x", "x": "a*y"})
    X = np.random.default_rng(0).random((2, 7))
    F = s.f(X)
    assert F.shape == (2, 7)
    assert np.allclose(F[0], X[1]) and np.allclose(F[1], -X[0])


@pytest.mark.parametrize(
    "bad",
    ['__import__("os")', "x.__class__", "x.real", "open(1)", "x + q", "exp(x);1", "lambda: 1", "[x]"],
)
def test_rejects_unsafe_or_unknown_input(bad):
    with pytest.raises(SystemParseError):
        ODESystem("t", ["x"], {"lam": 1.0}, [bad])


def test_rejects_bad_names():
    with pytest.raises(SystemParseError, match="lam"):
        ODESystem("t", ["x"], {"lambda": 1.0}, ["x"])
    with pytest.raises(SystemParseError):
        ODESystem("t", ["x"], {"sin": 1.0}, ["x"])
    with pytest.raises(SystemParseError):
        ODESystem("t", ["x", "x"], {}, ["x", "x"])


def test_exact_derivatives():
    s = get_system("vdp_bautin")
    x, p = np.array([0.3, -0.7]), s.param_dict(lam=0.2, mu=1.5)
    J = s.jac(x, p)
    h = 1e-6
    Jfd = np.column_stack([(s.f(x + h * e, p) - s.f(x - h * e, p)) / (2 * h) for e in np.eye(2)])
    assert np.allclose(J, Jfd, atol=1e-6)
    assert s.hessian(x, p).shape == (2, 2, 2)
    assert s.third_derivative(x, p).shape == (2, 2, 2, 2)


def test_round_trip_dict():
    s = get_system("lorenz")
    s2 = ODESystem.from_dict(s.to_dict())
    x = np.array([1.0, 2.0, 3.0])
    assert np.allclose(s.f(x), s2.f(x))


def test_library_loads():
    assert len(list_systems()) >= 12
    for name in list_systems():
        s = get_system(name)
        assert s.f(np.zeros(s.n) + 0.1).shape == (s.n,)


def test_windows_path_guard_is_noop_elsewhere():
    import os

    from nldlab._windows import ensure_env_dll_path
    if os.name != "nt":
        before = os.environ.get("PATH")
        assert ensure_env_dll_path() is False
        assert os.environ.get("PATH") == before

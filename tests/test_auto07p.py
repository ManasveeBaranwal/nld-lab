"""AUTO-07p cross-check: Fortran generation and the fold-of-cycles comparison always; the real runs only when
AUTO-07p is built (scripts/install_auto07p.bat)."""
import numpy as np
import pytest

from nldlab import auto07p as A
from nldlab.analysis import find_equilibria
from nldlab.crosscheck import _compare_lpc, start_points
from nldlab.systems import ODESystem


def bt():
    return ODESystem(name="bt", states=["x", "y"], params={"mu": -0.5, "nu": 1.0},
                     equations=["y", "mu + nu*x + x**2 - x*y"], param_ranges={"mu": [-1.0, 1.0], "nu": [-1.0, 1.0]})


def bautin():
    r2 = "(x**2 + y**2)"
    return ODESystem(name="bautin", states=["x", "y"], params={"mu": 0.5, "nu": 1.0},
                     equations=[f"mu*x + x*(nu*{r2} - {r2}**2) - y", f"mu*y + x + y*(nu*{r2} - {r2}**2)"],
                     param_ranges={"mu": [-0.61, 1.3], "nu": [-0.61, 1.3]})


def test_fortran_source_maps_states_and_parameters():
    src = A.fortran_source(bt(), 3)
    assert "SUBROUTINE FUNC" in src and "F(2)" in src and "PAR(1)" in src and "U(1)" in src
    text = A.constants(NDIM=2, ICP=[1, 2], UZSTOP={1: [-1.0, 1.0]})
    assert "NDIM" in text and "ICP" in text and "UZSTOP" in text


def test_fold_of_cycles_curve_comparison():
    mine = {"p1": [-0.04, -0.16, -0.36], "p2": [0.4, 0.8, 1.2]}
    exact = {"p1": [-(v * v) / 4 for v in (0.2, 0.6, 1.0, 1.3)], "p2": [0.2, 0.6, 1.0, 1.3]}
    ranges = {"mu": [-0.61, 1.3], "nu": [-0.61, 1.3]}
    row = _compare_lpc(mine, exact, "mu", "nu", ranges, "AUTO-07p")
    assert row["agree"] and row["diff"] < 0.02
    off = _compare_lpc({"p1": [0.3, 0.2], "p2": [0.4, 0.8]}, exact, "mu", "nu", ranges, "AUTO-07p")
    assert not off["agree"]
    assert _compare_lpc(mine, None, "mu", "nu", ranges, "AUTO-07p")["note"].startswith("AUTO-07p found no")
    assert _compare_lpc(None, None, "mu", "nu", ranges, "AUTO-07p") is None


needs_auto = pytest.mark.skipif(not A.installed(), reason="AUTO-07p is not built")


@needs_auto
def test_auto_bautin_hopf_gh_and_fold_of_cycles():
    s = bautin()
    vary = ["mu", "nu"]
    res = A.analyse(s, vary, s.param_ranges, start_points(s, vary, s.param_ranges, find_equilibria), True, log=lambda m: None)
    hopf = [p for p in res["one_param"]["mu"] if p["kind"] == "hopf"]
    assert hopf and abs(hopf[0]["p"]) < 1e-6 and hopf[0]["type"] == "subcritical" and abs(hopf[0]["l1"] - 2) < 1e-3
    assert any(t["kind"] == "gh" and abs(t["p1"]) < 1e-4 and abs(t["p2"]) < 1e-4 for t in res["two_param"])
    assert any(c["kind"] == "fold" and abs(c["p"] + 0.25) < 1e-3 for c in res["cycle_points"]["mu"])
    lpc = res["curves"]["lpc"]
    assert max(abs(a + b * b / 4) for a, b in zip(lpc["p1"], lpc["p2"])) < 1e-3


@needs_auto
def test_auto_bt_fold_and_bogdanov_takens():
    s = bt()
    vary = ["mu", "nu"]
    res = A.analyse(s, vary, s.param_ranges, start_points(s, vary, s.param_ranges, find_equilibria), True, log=lambda m: None)
    assert any(p["kind"] == "fold" and abs(p["p"] - 0.25) < 1e-4 for p in res["one_param"]["mu"])
    assert any(t["kind"] == "bt" and abs(t["p1"]) < 1e-4 and abs(t["p2"]) < 1e-4 for t in res["two_param"])


def test_compare_merges_repeated_points_and_names_branch_points_as_folds():
    from nldlab.crosscheck import compare
    ours = {"one_param": {"nu": {"special": [{"kind": "H", "p": 2.0, "x": [1.0, 0.0], "type": "supercritical"}]},
                          "mu": {"special": [{"kind": "LP", "p": 0.0, "x": [0.0, 0.0]}]}}}
    other = {"one_param": {"nu": [{"kind": "hopf", "p": p, "x": [1.0, 0.0], "type": "supercritical"}
                                  for p in (2.0000002, 2.0000222, 1.9999938)],
                           "mu": [{"kind": "bp", "p": -4e-11, "x": [0.0, 0.0]}]},
             "two_param": [], "cycles": {}, "curves": {}}
    c = compare(ours, other, {"mu": [-0.27, 1.3], "nu": [0.16, 2.3]})
    assert c["total"] == 2 and c["agree"] == 2
    assert sorted(r["kind"] for r in c["rows"]) == ["Hopf", "fold"]


def test_cycle_values_look_closely_on_both_sides_of_a_hopf_point():
    from nldlab.analysis.cycles import _hopf_at, cycle_values
    v = cycle_values(-0.27, 1.3, 15, [0.46557])
    near = v[np.abs(v - 0.46557) < 0.0045]
    assert (near < 0.46557).any() and (near > 0.46557).any() and len(v) > 15
    hp1, hp2 = np.array([0.1, 0.3, 0.2, 0.4]), np.array([0.0, 0.0, 1.0, 1.0])
    assert np.allclose(_hopf_at(hp1, hp2, 0.5), [0.15, 0.35]) and np.allclose(_hopf_at(hp1, hp2, 1.0), [0.2, 0.4])


@pytest.mark.slow
def test_narrow_cycle_window_after_a_supercritical_hopf_is_found():
    """td_check_2 at nu = 1: stable cycles only for 0.4611 < mu < 0.4656 (AUTO-07p and BifurcationKit agree)."""
    from nldlab.analysis import find_planar_cycles
    from nldlab.analysis.cycles import cycle_values
    s = ODESystem(name="td", states=["x", "y"], params={"mu": 1.0, "nu": 1.0},
                  equations=["y", "mu - x**2 + y*(nu - x**3 - x)"], param_ranges={"mu": [-0.27, 1.3], "nu": [0.16, 2.3]},
                  region={"x": [-1.6, 2.4], "y": [-0.83, 2.4]})
    stable = [v for v in cycle_values(-0.27, 1.3, 15, [0.46557]) if v > 0      # no equilibrium for mu < 0
              for c in find_planar_cycles(s, {"mu": float(v), "nu": 1.0}, profile=False) if c.stable]
    assert stable and all(0.4611 < v < 0.4656 for v in stable)

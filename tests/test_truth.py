"""Ground truth = AUTO-07p, checked against NLD-Lab's engine and BifurcationKit (no AUTO-07p needed here)."""
import numpy as np

from nldlab import truth as T
from nldlab.compare.scorecard import Curves

R = {"mu": [-0.27, 1.3], "nu": [0.16, 2.3]}


def ours(hopf_mu=0.46557, with_nu=True):
    one = {"mu": {"special": [{"kind": "H", "p": hopf_mu, "x": [0.68, 0.0], "type": "supercritical"}], "cycles": []}}
    if with_nu:
        one["nu"] = {"special": [{"kind": "H", "p": 2.0, "x": [1.0, 0.0], "type": "supercritical"}], "cycles": []}
    return {"one_param": one, "two_param": {"p1": "mu", "p2": "nu", "codim2": [{"kind": "GH", "p1": 0.3333, "p2": 0.7698}],
                                            "lpc": None, "curves": {}}}


def tool(hopf_mu=0.46557, nu_hopf=True, gh=True):
    one = {"mu": [{"kind": "hopf", "p": hopf_mu, "x": [0.68, 0.0], "type": "supercritical"}],
           "nu": [{"kind": "hopf", "p": 2.0, "x": [1.0, 0.0], "type": "supercritical"}] if nu_hopf else []}
    return {"one_param": one, "two_param": [{"kind": "gh", "p1": 0.3333, "p2": 0.7698}] if gh else [],
            "cycles": {}, "curves": {}, "cycle_points": {}, "errors": []}


def status(points, where, kind):
    return [r["status"] for r in points if r["where"] == where and r["kind"] == kind]


def test_all_agree():
    pts = T.consensus(ours(), tool(), tool(), R)
    assert {r["status"] for r in pts} == {"agree"} and len(pts) == 3


def test_one_tool_differs_auto_stands():
    pts = T.consensus(ours(hopf_mu=0.40), tool(), tool(), R)
    assert status(pts, "mu", "Hopf") == ["auto"]
    assert next(r for r in pts if r["where"] == "mu" and r["kind"] == "Hopf")["value"] == 0.46557


def test_two_tools_differ_means_recheck():
    pts = T.consensus(ours(), tool(hopf_mu=0.40), tool(), R)            # AUTO says 0.40, both others 0.46557
    assert "recheck" in status(pts, "mu", "Hopf")
    pts = T.consensus(ours(), tool(nu_hopf=False), tool(), R)           # AUTO misses a point both others find
    miss = [r for r in pts if r.get("missing_in_auto")]
    assert miss and miss[0]["status"] == "recheck" and miss[0]["where"] == "nu"


def test_without_bifurcationkit_auto_stands_against_nldlab():
    pts = T.consensus(ours(hopf_mu=0.40), tool(), None, R)
    assert status(pts, "mu", "Hopf") == ["auto"]


def test_scorecard_truth_moves_to_auto_values():
    c = Curves("truth", "mu", "nu", hopf=[(1.0, 0.47, -0.05)], gh=[(0.3, 0.8)], lpc=[(1.0, 0.40)])
    truth = {"points": [{"where": "mu, nu", "kind": "Bautin", "value": [0.3333, 0.7698], "status": "agree", "tools": {}}],
             "curves": {"hopf": {"p1": [0.30, 0.46557, 0.60], "p2": [0.8, 1.0, 1.2]},
                        "lpc": {"p1": [0.39, 0.4611, 0.55, 0.4611], "p2": [0.9, 1.0, 1.1, 1.0]}}}
    T.apply_to_curves(c, truth, (-0.27, 1.3), lpc_p2_values=[1.0])
    assert abs(c.hopf[0][1] - 0.46557) < 1e-9 and c.hopf[0][2] == -0.05
    assert c.gh == [(0.3333, 0.7698)]
    assert len(c.lpc) == 1 and abs(c.lpc[0][1] - 0.4611) < 1e-9


def test_cycle_window_scoring():
    """Fold of cycles is scored by the cycle window (distance to the model's own Hopf curve), so a narrow
    window is judged even when it is much thinner than the position tolerance."""
    from nldlab.compare.scorecard import Curves, compare_curves
    sl = [1.0, 1.5, 2.0]
    t = Curves("t", "mu", "nu", hopf=[(v, 0.5 * v, -1.0) for v in sl], lpc=[(v, 0.5 * v - 0.004) for v in sl])
    shifted = Curves("m", "mu", "nu", hopf=[(v, 0.5 * v + 0.01, -1.0) for v in sl],
                     lpc=[(v, 0.5 * v + 0.01 - 0.0045) for v in sl])       # whole picture shifted, window right
    wrong_side = Curves("w", "mu", "nu", hopf=[(v, 0.5 * v, -1.0) for v in sl], lpc=[(v, 0.5 * v + 0.004) for v in sl])
    a = compare_curves(t, shifted, (0, 2), (1, 2))
    b = compare_curves(t, wrong_side, (0, 2), (1, 2))
    assert a["lpc_found"] == 1.0 and abs(a["lpc_window_err"] - 0.125) < 1e-9
    assert b["lpc_found"] == 0.0 and b["lpc_found_all"] == 1.0


def test_cycle_end_is_not_a_fold_of_cycles():
    """A stable cycle that ends at a homoclinic loop (Bogdanov-Takens) is scored as a cycle end, not as a fold of
    cycles; next to another tool's fold-of-cycles curve (a fold glued to a homoclinic loop) it counts as that fold."""
    import numpy as np

    from nldlab.compare.scorecard import Curves, compare_curves
    from nldlab.crosscheck import _compare_lpc
    from nldlab.figdata import two_param

    ranges = {"a": [-1.0, 1.0], "b": [-2.0, 2.0]}
    ends = {"p1": [-0.3, -0.6], "p2": [-1.0, -1.5]}
    # BT: no tool has a fold of cycles, ours has only cycle ends -> no disagreement row
    assert _compare_lpc(None, None, "a", "b", ranges, "AUTO-07p", ends=ends) is None
    # td_check_2-like: the other tool's fold-of-cycles curve passes through our cycle ends -> they agree
    theirs = {"p1": [-0.2, -0.4, -0.7], "p2": [-0.5, -1.0, -1.5]}
    theirs["p1"][1], theirs["p1"][2] = -0.301, -0.601
    row = _compare_lpc(None, theirs, "a", "b", ranges, "AUTO-07p", ends=ends)
    assert row["agree"] and "2 points" in row["note"]
    # a cycle end far from their curve is left out (it is a homoclinic loop, not their fold)
    row = _compare_lpc(None, theirs, "a", "b", ranges, "AUTO-07p", ends={"p1": [0.5], "p2": [-1.0]})
    assert row["ours"] is None and not row["agree"]

    # figure data: edge points go to cyc_end
    class R:
        p1, p2, codim2 = "a", "b", []

        @staticmethod
        def curve(kind):
            return {"p1": np.array([]), "p2": np.array([])}
    fd = two_param(R, {"p1": np.array([0.1, -0.3]), "p2": np.array([1.0, -1.0]), "edge": np.array([False, True])})
    assert fd["lpc"] == {"p1": [0.1], "p2": [1.0]} and fd["cyc_end"] == {"p1": [-0.3], "p2": [-1.0]}

    # scorecard: cycle ends are scored on their own; a model's fold point may stand for a true cycle end
    truth = Curves("t", "a", "b", cyc_end=[(-1.0, -0.3), (-1.5, -0.6)])
    model = Curves("m", "a", "b", lpc=[(-1.0, -0.32)], cyc_end=[(-1.5, -0.6)])
    m = compare_curves(truth, model, ranges["a"], ranges["b"])
    assert m["cyc_end_found"] == 1.0 and abs(m["cyc_end_err_rel"] - 0.005) < 1e-9
    assert "lpc_found" not in m                 # no true fold of cycles: nothing to score there


def test_clean_points_drops_range_end_and_pitchfork_fold():
    from nldlab.crosscheck import clean_points
    pts = [{"kind": "bp", "p": 0.5, "x": [0, 0, 0]},             # start of the range: not a bifurcation
           {"kind": "bp", "p": 1.0, "x": [0, 0, 0]},             # pitchfork
           {"kind": "fold", "p": 1.0, "x": [1e-9, 1e-9, 0]},     # the same pitchfork seen from its side branch
           {"kind": "fold", "p": 3.0, "x": [2, 0, 0]},           # a real fold elsewhere
           {"kind": "hopf", "p": 24.74, "x": [7.9, 7.9, 23.7]}]
    kept = clean_points(pts, 0.5, 30.0)
    assert [(s["kind"], s["p"]) for s in kept] == [("bp", 1.0), ("fold", 3.0), ("hopf", 24.74)]

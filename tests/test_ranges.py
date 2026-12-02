"""Range suggestion: drop the stretch without equilibria, keep every feature."""
from types import SimpleNamespace

from nldlab.ranges import suggest


def _fig(branch_p, special_p, cycles_p=()):
    return {"one_param": {"mu": {"branches": [{"p": branch_p}], "special": [{"p": v} for v in special_p],
                                 "cycles": [{"p": v} for v in cycles_p]}}}


def test_empty_stretch_is_dropped_features_kept():
    s = SimpleNamespace(param_ranges={"mu": [-1.0, 1.0]})
    sug = suggest(s, _fig([0.0, 0.5, 1.0], [0.0, 0.47], [0.46, 0.6]))
    lo, hi = sug["ranges"]["mu"]
    assert -1.0 < lo <= 0.0 and hi == 1.0          # fold at 0 and every Hopf point / cycle kept
    assert sug["share"]["mu"] == 50 and sug["found"]["mu"] == [0.0, 0.6]


def test_no_suggestion_when_equilibria_everywhere():
    s = SimpleNamespace(param_ranges={"mu": [-1.0, 1.0]})
    assert suggest(s, _fig([-1.0, 0.0, 1.0], [0.2]))["ranges"] == {}

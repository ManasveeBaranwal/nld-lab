"""Threshold sensitivity of the experiments report: the cycle-window tolerance is re-scored per level."""
import math

from nldlab.compare.scorecard import LPC_WINDOW_REL, lpc_found_at
from nldlab.experiments import LEVELS, _at_window, _fmt, _mean_sd


def test_lpc_found_at_levels():
    rel = [0.1, 0.3, 0.7, None]                 # None: no fold of cycles, or on the wrong side of the Hopf curve
    assert lpc_found_at(rel) == lpc_found_at(rel, LPC_WINDOW_REL) == 0.5
    got = {k: _at_window({"lpc_found": 0.5, "lpc_window_rel": rel}, v["window"])["lpc_found"] for k, v in LEVELS.items()}
    assert got == {"strict (3%)": 0.25, "default (5%)": 0.5, "lenient (10%)": 0.75}
    assert math.isnan(lpc_found_at([]))
    assert _at_window({"lpc_found": 1.0}, 0.25) == {"lpc_found": 1.0}       # older scorecards: unchanged


def test_missing_features_in_report():
    assert _fmt(*_mean_sd([math.inf, math.inf])) == "not found"
    assert _fmt(*_mean_sd([0.02, math.inf])) == "0.02 (1 not found)"
    assert _fmt(*_mean_sd([None, None])) == "–"

"""Regression tests for bugs found by sweeping every page with every library system."""
import time

import numpy as np

from nldlab import get_system
from nldlab.analysis import basin_map, symbolic_summary


def test_exact_analysis_does_not_hang_on_cubic_equilibria():
    t = time.time()
    out = symbolic_summary(get_system("fitzhugh_nagumo"), timeout=10)
    assert time.time() - t < 30
    assert out["equilibria"] is None and "too long" in out["note"]


def test_exact_analysis_still_works_and_is_isolated():
    out = symbolic_summary(get_system("lorenz"), timeout=10)
    assert len(out["equilibria"]) == 3
    inline = symbolic_summary(get_system("lorenz"), timeout=10, isolate=False)
    assert [str(e["char_poly"]) for e in out["equilibria"]] == [str(e["char_poly"]) for e in inline["equilibria"]]


def test_basins_on_the_phase_line():
    s = get_system("saddle_node")             # dx/dt = r + x^2 at r = -1: -1 stable, +1 unstable
    bm = basin_map(s, s.params, resolution=300, t_end=20)
    assert bm.labels.shape == (1, 300)
    fr = bm.fractions()
    assert abs(fr["escaped"] - 1 / 3) < 0.02 and len(bm.attractors) == 1
    assert np.allclose(bm.attractors[0].x, [-1.0], atol=1e-6)

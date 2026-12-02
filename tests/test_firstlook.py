"""The first look: what the equations alone say, the suggested set-up, and the interface around it."""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from nldlab import get_system  # noqa: E402
from nldlab.analysis.firstlook import first_look, first_look_inline  # noqa: E402


@pytest.fixture(scope="module")
def looks():
    return {n: first_look_inline(get_system(n)) for n in ("vdp_bautin", "brusselator", "lorenz", "duffing", "pitchfork")}


def kinds(look):
    return {o["kind"] for o in look["plane"]["codim2"]}


def test_bautin_point_organises_vdp(looks):
    lk = looks["vdp_bautin"]
    pl = lk["plane"]
    assert pl["pair"] == ["lam", "mu"] and kinds(lk) == {"Bautin"}
    o = pl["codim2"][0]
    assert abs(o["lam"]) < 1e-6 and abs(o["mu"]) < 1e-3
    for p in ("lam", "mu"):                                    # the point is well inside the box
        lo, hi = pl["box"][p]
        assert lo < o[p] < hi and min(o[p] - lo, hi - o[p]) > 0.2 * (hi - lo)
    assert "w0" in lk["scaling"]["removable"]                 # w0 only sets the time unit
    assert any(f["label"] == "Symmetry" for f in lk["structure"])


def test_closed_forms_and_conditions(looks):
    br = looks["brusselator"]
    hopf = next(f for f in br["conditions"] if f["label"].startswith("Hopf"))
    assert "B = A^2 + 1" in hopf["text"]
    assert not any(f["label"].startswith("Fold") for f in br["conditions"])    # det J = A^2 never changes sign
    assert len(br["plane"]["map"]["legend"]) >= 2
    du = looks["duffing"]
    bt = [o for o in du["plane"]["codim2"] if o["kind"] == "Bogdanov-Takens"]
    assert bt and abs(bt[0]["alpha"]) < 1e-6 and abs(bt[0]["delta"]) < 1e-6


def test_degenerate_lines_are_not_organising_points(looks):
    lo = looks["lorenz"]
    assert not [o for o in lo["plane"]["codim2"] if o.get("beta") == 0.0]
    crit = {(c["param"], c["kind"]) for c in lo["critical"]}
    assert ("beta", "fold or branch point") not in crit       # beta = 0: a line of equilibria, not a fold
    assert any(c["param"] == "rho" and abs(c["value"] - 24.7368) < 1e-3 for c in lo["critical"])


def test_one_parameter_and_bounded(looks):
    pf = looks["pitchfork"]
    assert pf["plane"]["pair"] == ["r"] and len(pf["plane"]["map"]["legend"]) == 2
    assert any(f["label"] == "Trapping ball" for f in pf["boundedness"])
    assert pf["region"] and pf["dt"]


def test_isolated_and_plain_json():
    lk = first_look(get_system("brusselator"))
    assert "error" not in lk
    json.dumps(lk)                                              # stored and exported as plain JSON


def test_balanced_sampling_feeds_thin_regions():
    from nldlab.analysis.firstlook import balanced_parameters, region_map_for
    s = get_system("duffing")
    pmap = region_map_for(s, ["alpha", "delta"], {"alpha": (-1, 1), "delta": (-0.5, 1)})
    P, shares = balanced_parameters(pmap, 4000, np.random.default_rng(0))
    area = dict(zip(pmap["legend"], pmap["fractions"]))
    small = min(area, key=area.get)
    assert shares[small] > area[small]                          # a small region gets more than its area
    assert P[:, 0].min() >= -1 and P[:, 0].max() <= 1


@pytest.fixture()
def app_root(tmp_path):
    from nldlab.jobs import Status, run_firstlook
    root = tmp_path / "runs"
    root.mkdir()
    (root / "assistant_settings.json").write_text(json.dumps(
        {"backend": "ollama", "model": "none", "url": "http://127.0.0.1:9", "auto_look": False}))
    run_firstlook({"system": "vdp_bautin"}, root, Status(root / "jobs" / "firstlook_t", "firstlook"))
    return root


def test_system_page_shows_and_applies_the_first_look(app_root, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("NLDLAB_RUNS", str(app_root))
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("FIRST LOOK" in c.value for c in at.sidebar.caption)
    assert any("Bautin" in m.value for m in at.markdown)
    at.button(key="look_box_system").click().run()
    assert not at.exception, [e.value for e in at.exception]
    spec = at.session_state["system_spec"]
    assert spec["param_ranges"]["lam"][0] < 0 < spec["param_ranges"]["lam"][1]
    assert spec["param_ranges"]["mu"][0] < 0 < spec["param_ranges"]["mu"][1]


def test_writer_runs_a_first_look_on_the_draft(app_root, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("NLDLAB_RUNS", str(app_root))
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=300)
    at.run()
    at.radio(key="system_source").set_value("Write a new system").run()
    assert not at.exception, [e.value for e in at.exception]
    jobs = [p.name for p in (app_root / "jobs").iterdir() if p.name.startswith("firstlook_")]
    assert len(jobs) >= 2                                       # the draft's first look was started


def test_train_page_offers_balanced_sampling(app_root, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("NLDLAB_RUNS", str(app_root))
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=300)
    at.run()
    at.switch_page("views/train.py").run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.radio(key="param_sampling").options == ["uniform over the ranges", "balanced across regions"]

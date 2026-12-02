"""Phase 4: recommender, background jobs (train/analyse) and the Streamlit pages."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from nldlab import get_system
from nldlab.assistant import explain, recommend, system_features

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]


def test_recommender_polynomial_and_symmetric():
    s = get_system("vdp_bautin")
    F, recs = recommend(s, ["lam", "mu"], 0.01)
    assert F.polynomial and F.odd_symmetric
    names = [r.name for r in recs]
    assert names[0] == "sindy"
    bif = next(r for r in recs if r.name == "bifnet")
    assert bif.arch.get("odd") is True
    assert all(r.reasons for r in recs)
    assert "sindy" in explain(F, recs)


def test_recommender_non_polynomial():
    from nldlab import ODESystem
    pend = ODESystem("pendulum", ["th", "om"], {"g": 1.0, "c": 0.2}, ["om", "-g*sin(th) - c*om"],
                     param_ranges={"c": (-0.5, 0.5)}, region={"th": (-3, 3), "om": (-3, 3)})
    F, recs = recommend(pend, ["c"], 0.01)
    assert not F.polynomial
    sindy = [r for r in recs if r.kind == "sindy"]
    assert not sindy or sindy[0].score < 0.9


def test_features_dimension():
    s = get_system("lorenz")
    assert system_features(s, list(s.param_ranges)[:1]).n_states == 3


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("p4") / "runs"
    cfg = {"system": "vdp_bautin", "vary": ["lam"],
           "data": {"n_chunks": 5000, "chunk_len": 10, "dt": 0.01},
           "models": [{"name": "sindy", "kind": "sindy", "arch": {}, "train": {}},
                      {"name": "mlp_map", "kind": "mlp_map", "arch": {"hidden": 16},
                       "train": {"epochs": 2, "batch_size": 500}}],
           "seeds": [0], "tag": "t4"}
    cfgf = root.parent / "train.json"
    root.mkdir(parents=True)
    cfgf.write_text(json.dumps(cfg))
    job = root / "jobs" / "train_t"
    r = subprocess.run([sys.executable, "-m", "nldlab.cli", "train", str(cfgf), "--job", str(job), "--root", str(root)],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    status = json.loads((job / "status.json").read_text())
    assert status["state"] == "done"
    return root, status["results"]["run_ids"]


def test_train_job(trained):
    from nldlab.registry import Registry
    root, ids = trained
    reg = Registry(root)
    assert len(ids) == 2
    assert {r["kind"] for r in reg.runs()} == {"sindy", "mlp_map"}
    assert reg.system_for_run(ids[0]).name == "vdp_bautin"
    # stored paths are relative, so the runs folder can be moved
    assert not Path(reg.runs()[0]["model_path"]).is_absolute()
    reg.load_model(ids[0])


def test_analyse_job(trained):
    root, ids = trained
    cfgf = root.parent / "an.json"
    cfgf.write_text(json.dumps({"run_ids": ids, "quick": True}))
    job = root / "jobs" / "analyse_t"
    r = subprocess.run([sys.executable, "-m", "nldlab.cli", "analyse", str(cfgf), "--job", str(job), "--root", str(root)],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    data = json.loads((job / "scorecard.json").read_text())
    assert (job / "comparison.png").exists() and (job / "comparison.pdf").exists()
    assert (job / "scorecard.csv").exists() and data["run_ids"] == ids
    sindy = next(v for k, v in data["models"].items() if k.endswith("sindy"))
    assert sindy["metrics"]["replicates"]


@pytest.mark.parametrize("page", ["views/system.py", "views/analysis.py", "views/train.py",
                                  "views/results.py", "views/library.py", "views/projects.py"])
def test_pages_load(page, trained, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    root, _ = trained
    monkeypatch.setenv("NLDLAB_RUNS", str(root))
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=180)
    at.run()
    if page != "views/system.py":
        at.switch_page(page)
        at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.header


def test_analysis_page_computes(trained, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    root, _ = trained
    monkeypatch.setenv("NLDLAB_RUNS", str(root))
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=300)
    at.run()
    at.switch_page("views/analysis.py").run()
    at.button(key="d1_go").click().run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [b.proto.label for b in at.get("download_button")]
    assert {"Figure PNG", "Figure PDF", "Figure SVG", "Everything (zip)"} <= set(labels), labels


def test_library_downloads(trained, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    root, ids = trained
    monkeypatch.setenv("NLDLAB_RUNS", str(root))
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=180)
    at.run()
    at.switch_page("views/library.py").run()
    assert not at.exception, [e.value for e in at.exception]
    labels = " | ".join(b.proto.label for b in at.get("download_button"))
    assert "Dataset" in labels and "Download this model" in labels


def test_model_bundle(trained):
    from nldlab.export import model_bundle, models_bundle
    from nldlab.registry import Registry
    import io, zipfile
    root, ids = trained
    reg = Registry(root)
    z = zipfile.ZipFile(io.BytesIO(model_bundle(reg, ids[0], ["dx/dt = y"])))
    assert {"model.pt", "history.json", "run.json", "README.txt", "equations.txt"} <= set(z.namelist())
    assert json.loads(z.read("run.json"))["system_definition"]["name"] == "vdp_bautin"
    z = zipfile.ZipFile(io.BytesIO(models_bundle(reg, ids)))
    assert "summary.csv" in z.namelist() and sum(n.endswith("model.pt") for n in z.namelist()) == len(ids)

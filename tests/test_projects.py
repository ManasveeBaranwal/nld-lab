"""Projects: everything about one system, exported to a zip and imported on another computer."""
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nldlab import ODESystem, get_system  # noqa: E402


def my_system() -> ODESystem:
    d = get_system("vdp_bautin").to_dict()
    d["name"] = "my_vdp"
    d["param_ranges"] = {"lam": [-0.5, 0.5]}
    return ODESystem.from_dict(d)


def _cli(kind, cfg, root, job):
    cfgf = root.parent / f"{job}.json"
    cfgf.write_text(json.dumps(cfg))
    r = subprocess.run([sys.executable, "-m", "nldlab.cli", kind, str(cfgf), "--job", str(root / "jobs" / job),
                        "--root", str(root)], cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return json.loads((root / "jobs" / job / "status.json").read_text())


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj") / "runs"
    root.mkdir(parents=True)
    spec = my_system().to_dict()
    st = _cli("train", {"system": spec, "vary": ["lam"], "data": {"n_chunks": 3000, "chunk_len": 10, "dt": 0.01},
                        "models": [{"name": "sindy", "kind": "sindy", "arch": {}, "train": {}},
                                   {"name": "mlp_map", "kind": "mlp_map", "arch": {"hidden": 8},
                                    "train": {"epochs": 1, "batch_size": 500}}],
                        "seeds": [0], "tag": "p"}, root, "train_p")
    ids = st["results"]["run_ids"]
    _cli("analyse", {"run_ids": ids, "quick": True}, root, "analyse_p")
    _cli("system_analysis", {"system": spec, "cycles": False, "basin_resolution": 30, "basin_t": 10}, root,
         "system_analysis_p")
    from nldlab.project import Project
    Project(root, "my_vdp").save_chat([{"role": "user", "content": "where is the Hopf?"},
                                       {"role": "assistant", "content": "at lam = 0"}])
    return root, ids


def test_contents_lists_everything(project):
    from nldlab.project_io import contents
    from nldlab.registry import Registry
    root, ids = project
    c = contents(root, Registry(root), "my_vdp")
    assert c["analysis"] == "current" and len(c["runs"]) == 2 and len(c["datasets"]) == len({r["dataset_id"] for r in c["runs"]})
    assert len(c["scorecards"]) == 1 and c["chat"] == 2


def test_export_then_import(project, tmp_path):
    from nldlab.project import Project
    from nldlab.project_io import contents, export_project, import_project, read_manifest
    from nldlab.registry import Registry
    root, ids = project
    data = export_project(root, Registry(root), "my_vdp")
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert "my_vdp/system.json" in names and "my_vdp/analysis/summary.json" in names
    assert any(n.endswith("model.pt") for n in names) and any(n.endswith(".npz") for n in names)
    assert any(n.startswith("my_vdp/scorecards/") for n in names) and "my_vdp/chat.json" in names
    assert any(n.endswith(".png") and "/analysis/" in n for n in names)
    assert not any(n.endswith(".pkl") for n in names)                 # nothing pickled leaves the computer
    summ = json.loads(zipfile.ZipFile(io.BytesIO(data)).read("my_vdp/analysis/summary.json"))
    assert any("Hopf at lam = 0" in c for c in summ["critical"])

    assert read_manifest(data)["system"].name == "my_vdp"
    other = tmp_path / "runs"
    reg2 = Registry(other)
    out = import_project(other, reg2, data)
    assert out["name"] == "my_vdp" and len(out["models"]) == 2 and len(out["datasets"]) >= 1
    assert len(out["scorecards"]) == 1 and out["chat"] == 2 and not out["skipped"]
    c = contents(other, reg2, "my_vdp")
    assert len(c["runs"]) == 2 and len(c["scorecards"]) == 1 and c["imported"]["original_name"] == "my_vdp"
    assert c["analysis"] == "none"                                   # recomputed here, never unpickled
    assert reg2.system_for_run(out["models"][0]).name == "my_vdp"
    reg2.load_model(out["models"][0])
    sc = json.loads((other / "jobs" / out["scorecards"][0] / "scorecard.json").read_text())
    assert sorted(sc["run_ids"]) == sorted(out["models"])
    assert Project(other, "my_vdp").load_chat()[1]["content"] == "at lam = 0"

    again = import_project(other, reg2, data)                         # same definition: same project
    assert again["name"] == "my_vdp"
    d = my_system().to_dict()
    d["params"]["lam"] = 0.3
    from nldlab.project import Project as P
    P(tmp_path / "r3", "my_vdp").save_system(ODESystem.from_dict(d))  # a different system with the same name
    assert import_project(tmp_path / "r3", Registry(tmp_path / "r3"), data)["name"] == "my_vdp_2"


def test_import_refuses_unsafe_zips(tmp_path):
    from nldlab.project_io import ProjectImportError, import_project
    from nldlab.registry import Registry

    def z(files):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zz:
            for k, v in files.items():
                zz.writestr(k, v)
        return buf.getvalue()

    man = json.dumps({"format": "nldlab-project", "version": 1, "name": "x"})
    good = json.dumps(my_system().to_dict())
    reg = Registry(tmp_path / "runs")
    with pytest.raises(ProjectImportError):
        import_project(tmp_path / "runs", reg, z({"p/manifest.json": man, "p/system.json": good, "p/../evil.txt": "x"}))
    with pytest.raises(ProjectImportError):
        import_project(tmp_path / "runs", reg, z({"p/system.json": good}))
    bad = my_system().to_dict()
    bad["equations"]["x"] = "__import__('os').system('echo hi')"
    with pytest.raises(ValueError):
        import_project(tmp_path / "runs", reg, z({"p/manifest.json": man, "p/system.json": json.dumps(bad)}))
    # a model file that is a pickle with code in it is skipped, not loaded
    import pickle
    run = {"id": 1, "kind": "mlp_map", "hparams": {}, "train_config": {}, "metrics": {}}
    out = import_project(tmp_path / "runs", reg, z({"p/manifest.json": man, "p/system.json": good,
                                                   "p/models/run1/run.json": json.dumps(run),
                                                   "p/models/run1/model.pt": pickle.dumps(Exception("boom"))}))
    assert not out["models"] and out["skipped"]


def test_projects_page_and_saved_chat(project, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    root, _ = project
    monkeypatch.setenv("NLDLAB_RUNS", str(root))
    monkeypatch.setenv("NLDLAB_FAKE_LLM", "1")
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=300)
    at.run()
    at.switch_page("views/projects.py").run()
    assert not at.exception, [e.value for e in at.exception]
    at.selectbox(key="proj_pick").select("my_vdp").run()
    labels = " | ".join(b.proto.label for b in at.get("download_button"))
    assert "Export my_vdp" in labels
    assert "my_vdp" in at.dataframe[0].value["project"].tolist()
    # opening the project brings back its saved conversation
    at.button(key="proj_open").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["chat:my_vdp"][1]["content"] == "at lam = 0"

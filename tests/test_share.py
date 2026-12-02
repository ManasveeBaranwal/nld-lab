"""Opt-in sharing: contribution bundles, privacy, consent, the maintainer's collection, withdrawal, safe loading."""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from nldlab.collect import BundleError, collect, read_bundle, withdraw  # noqa: E402
from nldlab.share import (CONSENT_ITEMS, Contributor, Receipt, Selection, list_receipts, plan_contribution,  # noqa: E402
                          policy_text, valid_orcid, write_contribution)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    """A registry with two trained models of a custom system and one analysis of both."""
    base = tmp_path_factory.mktemp("share")
    root = base / "runs"
    root.mkdir()
    system = {"name": "secret_osc", "states": ["u", "v"], "params": {"kappa": 0.5, "omega": 1.0},
              "equations": {"u": "v", "v": "-omega**2*u + v*(kappa - u**2)"},
              "param_ranges": {"kappa": [-1, 1]}, "region": {"u": [-3, 3], "v": [-3, 3]}}
    cfg = {"system": system, "vary": ["kappa"], "data": {"n_chunks": 3000, "chunk_len": 10, "dt": 0.01},
           "models": [{"name": "sindy", "kind": "sindy", "arch": {"degree": 3}, "train": {}},
                      {"name": "mlp", "kind": "mlp_map", "arch": {"hidden": 16}, "train": {"epochs": 2}}],
           "seeds": [0], "tag": "exp1"}
    (base / "train.json").write_text(json.dumps(cfg))
    r = subprocess.run([sys.executable, "-m", "nldlab.cli", "train", str(base / "train.json"), "--job",
                        str(root / "jobs" / "train_t"), "--root", str(root)], cwd=ROOT, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    ids = json.loads((root / "jobs" / "train_t" / "status.json").read_text())["results"]["run_ids"]
    job = root / "jobs" / "analyse_t"
    job.mkdir()
    (job / "scorecard.json").write_text(json.dumps({
        "truth": {"param": "kappa", "points": [{"kind": "H", "p": 0.0}]}, "run_ids": ids, "thresholds": {},
        "models": {f"{i}:m": {"metrics": {"replicates": True, "special_err": 0.01}} for i in ids}}))
    (job / "comparison.png").write_bytes(b"\x89PNG fake")
    from nldlab.registry import Registry
    return Registry(root), root, ids, base


def _texts(zip_path):
    z = zipfile.ZipFile(zip_path)
    return {n: z.read(n) for n in z.namelist()}


def test_full_contribution(lab, monkeypatch):
    reg, root, ids, base = lab
    monkeypatch.setenv("NLDLAB_SHARE_EMAIL", "maintainer@example.org")
    plan = plan_contribution(reg, root / "jobs", Selection(ids, include_datasets=True),
                             Contributor("A. Researcher", "IIT", "0000-0002-1825-0097", "test system"))
    paths = [f.path for f in plan.files]
    assert "systems/secret_osc.json" in paths and "analyses/analyse_t/comparison.png" in paths
    assert sum(p.endswith("model.pt") for p in paths) == 2 and any(p.endswith(".npz") for p in paths)
    rec = write_contribution(plan, base / "out", "CC-BY-4.0", CONSENT_ITEMS)
    files = _texts(rec.zip_path)
    cid = rec.contribution_id
    man = json.loads(files[f"{cid}/manifest.json"])
    assert man["contributor"]["orcid"] == "0000-0002-1825-0097" and man["license"] == "CC-BY-4.0"
    assert len(man["consent"]["items"]) == 3 and man["recipient"] == "maintainer@example.org"
    # no local folders anywhere in the readable files
    for n, b in files.items():
        if n.endswith((".json", ".txt")):
            assert str(base).encode() not in b and str(Path.home()).encode() not in b, n
    # model files open in PyTorch's safe mode
    for n, b in files.items():
        if n.endswith("model.pt"):
            p = base / "m.pt"
            p.write_bytes(b)
            torch.load(p, weights_only=True)
    assert "maintainer@example.org" in rec.mailto() and "NLD-Lab%20data%20contribution" in rec.mailto()
    assert list_receipts(base / "out")[0].contribution_id == cid
    assert Receipt.load(rec.folder).withdrawal_key == rec.withdrawal_key


def test_private_system_reveals_nothing(lab):
    reg, root, ids, base = lab
    plan = plan_contribution(reg, root / "jobs", Selection(ids, private_systems={"secret_osc"}, include_datasets=True))
    paths = [f.path for f in plan.files]
    assert not any(p.endswith((".pt", ".png", ".npz")) for p in paths)
    blob = b"".join(f.content() for f in plan.files)
    for secret in (b"secret_osc", b"kappa", b"omega", b'"u"', b'"v"', b"u**2", b"exp1"):
        assert secret not in blob, secret
    card = json.loads(next(f for f in plan.files if f.path.startswith("systems/")).content())
    assert card["private"] and card["features"]["n_states"] == 2 and card["features"]["polynomial"]
    sc = json.loads(next(f for f in plan.files if f.path.endswith("scorecard.json")).content())
    assert "truth" not in sc


def test_consent_and_license_required(lab):
    reg, root, ids, base = lab
    plan = plan_contribution(reg, root / "jobs", Selection(ids))
    with pytest.raises(ValueError, match="consent"):
        write_contribution(plan, base / "out2", "CC-BY-4.0", CONSENT_ITEMS[:2])
    with pytest.raises(ValueError, match="license"):
        write_contribution(plan, base / "out2", "GPL", CONSENT_ITEMS)
    assert valid_orcid("") and valid_orcid("0000-0002-1825-009X") and not valid_orcid("12345")
    assert "{" not in policy_text()


def test_collect_and_withdraw(lab):
    reg, root, ids, base = lab
    inbox = base / "inbox"
    inbox.mkdir()
    recs = [write_contribution(plan_contribution(reg, root / "jobs", Selection(ids, private_systems=priv),
                                                 Contributor(name)), base / "out3", lic, CONSENT_ITEMS)
            for priv, name, lic in ((set(), "A. Researcher", "CC-BY-4.0"), ({"secret_osc"}, "", "CC0-1.0"))]
    for r in recs:
        (inbox / r.zip_path.name).write_bytes(r.zip_path.read_bytes())
    # tampered and malicious files
    good = _texts(recs[0].zip_path)
    with zipfile.ZipFile(inbox / "tampered.zip", "w") as z:
        for n, b in good.items():
            z.writestr(n, b.replace(b'"mlp_map"', b'"MLP_MAP"') if n.endswith("run.json") else b)
    with zipfile.ZipFile(inbox / "evil.zip", "w") as z:
        z.writestr(f"{recs[0].contribution_id}/../evil.txt", "x")
    (inbox / "junk.zip").write_bytes(b"not a zip")
    db = base / "db"
    s = collect(inbox, db)
    assert s["contributions"] == 2 and s["rejected"] == 3 and s["named_contributors"] == 1
    assert s["runs"] == 4 and s["unique_runs"] == 2            # the same runs sent twice count once
    assert s["combined_license"] == "CC-BY-4.0"
    rows = (db / "contributors.csv").read_text()
    assert "A. Researcher" in rows
    with pytest.raises(BundleError, match="checksum"):
        read_bundle(inbox / "tampered.zip")
    # withdrawal
    with pytest.raises(ValueError, match="key"):
        withdraw(db, recs[0].contribution_id, "wrong")
    assert "deleted" in withdraw(db, recs[0].contribution_id, recs[0].withdrawal_key)
    s = collect(inbox, db)
    assert s["contributions"] == 1 and not (db / "bundles" / recs[0].zip_path.name).exists()
    assert "withdrawn by the contributor" in (db / "rejected.csv").read_text()


def test_withdrawal_before_arrival(lab, tmp_path):
    reg, root, ids, base = lab
    rec = write_contribution(plan_contribution(reg, root / "jobs", Selection(ids)), tmp_path / "o", "CC0-1.0",
                             CONSENT_ITEMS)
    assert "recorded" in withdraw(tmp_path / "db", rec.contribution_id, rec.withdrawal_key)
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / rec.zip_path.name).write_bytes(rec.zip_path.read_bytes())
    assert collect(tmp_path / "in", tmp_path / "db")["contributions"] == 0


def test_unsafe_model_file_refused(tmp_path):
    import numpy as np

    from nldlab.models import build_model, load_model
    m = build_model("mlp_map", 2, 1, 0.01, seed=0)
    torch.save({"config": m.config(), "state_dict": m.state_dict(), "extra": np.zeros(3)}, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="safe mode"):
        load_model(tmp_path / "old.pt")
    load_model(tmp_path / "old.pt", trusted=True)


def test_share_page(lab, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    reg, root, ids, base = lab
    monkeypatch.setenv("NLDLAB_RUNS", str(root))
    monkeypatch.setenv("NLDLAB_SHARE_EMAIL", "maintainer@example.org")
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=180)
    at.run()
    at.switch_page("views/share.py").run()
    assert not at.exception, [e.value for e in at.exception]
    prepare = lambda: [b for b in at.button if b.label == "Prepare contribution"][0]  # noqa: E731
    assert prepare().disabled
    at.multiselect(key="share_exps").set_value(["exp1"]).run()
    at.checkbox(key="private_secret_osc").check().run()
    assert prepare().disabled                     # consent still missing
    for i in range(3):
        at.checkbox(key=f"consent_{i}").check()
    at.run()
    prepare().click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("is ready" in s.value for s in at.success)
    assert "1 · Open the email draft" in [b.proto.label for b in at.get("link_button")]
    rec = list_receipts(root / "contributions")[0]
    assert rec.manifest["contents"]["private_systems"] == 1

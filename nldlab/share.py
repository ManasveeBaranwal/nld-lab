"""Optional sharing of results with the NLD-Lab maintainer, for the community dataset and scientific papers.

Nothing in this module sends anything. It builds a contribution bundle (a zip) from exactly what the person
selected and previewed, records their consent, keeps a receipt on this computer (with a private withdrawal
key), and writes the email they send themselves, with the zip attached.

    plan = plan_contribution(reg, jobs_dir, Selection(run_ids=[7, 8]), Contributor(name="A. Researcher"))
    receipt = write_contribution(plan, out_dir, license="CC-BY-4.0", consent=CONSENT_ITEMS)
    receipt.mailto()          # mailto: link that opens the email draft
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import secrets
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from . import __version__

SCHEMA = 1
HERE = Path(__file__).resolve().parent
CONFIG_FILE = HERE / "share_config.json"
POLICY_FILE = HERE / "data_sharing_policy.md"

LICENSES = {
    "CC-BY-4.0": "Creative Commons Attribution 4.0: anyone may reuse the data if they cite the dataset",
    "CC0-1.0": "Creative Commons Zero 1.0: public domain, reuse without conditions",
}
CONSENT_ITEMS = [
    "I have the right to share these results, and they contain no confidential information and no personal "
    "information about other people.",
    "I agree that the NLD-Lab maintainer uses them for scientific research and publication, as described in the "
    "data sharing policy.",
    "I agree that they are published as part of the NLD-Lab community dataset under the license I chose, and that "
    "credit is given only through citation of that dataset (with my name in its contributor list if I give it).",
]


# ---------------------------------------------------------------- configuration and policy
def config() -> dict:
    """Maintainer details. NLDLAB_SHARE_EMAIL overrides the address (for forks and tests)."""
    cfg = {"maintainer_name": "the maintainer", "maintainer_email": "", "dataset_name": "NLD-Lab community dataset",
           "max_email_mb": 20, "policy_version": "1.0"}
    try:
        cfg.update(json.loads(CONFIG_FILE.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        pass
    if os.environ.get("NLDLAB_SHARE_EMAIL"):
        cfg["maintainer_email"] = os.environ["NLDLAB_SHARE_EMAIL"]
    return cfg


def policy_text(cfg: dict | None = None) -> str:
    cfg = cfg or config()
    text = POLICY_FILE.read_text(encoding="utf-8")
    email = cfg["maintainer_email"] or "(maintainer email not set)"
    return (text.replace("{maintainer_name}", cfg["maintainer_name"]).replace("{maintainer_email}", email)
            .replace("{dataset_name}", cfg["dataset_name"]).replace("{policy_version}", cfg["policy_version"]))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


# ---------------------------------------------------------------- what to share
@dataclass
class Selection:
    run_ids: list[int]
    private_systems: set[str] = field(default_factory=set)    # system names whose equations stay private
    include_models: bool = True
    include_curves: bool = True
    include_figures: bool = True
    include_datasets: bool = False
    include_environment: bool = True


@dataclass
class Contributor:
    name: str = ""          # empty: anonymous
    affiliation: str = ""
    orcid: str = ""
    note: str = ""          # what the systems are, where they come from, anything useful

    def record(self) -> dict:
        if not self.name.strip():
            return {"anonymous": True}
        d = {"name": self.name.strip()}
        if self.affiliation.strip():
            d["affiliation"] = self.affiliation.strip()
        if self.orcid.strip():
            d["orcid"] = self.orcid.strip()
        return d


@dataclass
class PlannedFile:
    path: str               # inside the bundle folder
    description: str
    data: bytes | None = None
    source: Path | None = None      # large files are read only when the zip is written
    size: int = 0

    def content(self) -> bytes:
        return self.data if self.data is not None else self.source.read_bytes()


@dataclass
class Plan:
    contribution_id: str
    files: list[PlannedFile]
    summary: dict
    contributor: Contributor
    warnings: list[str] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)

    def file(self, path: str) -> PlannedFile:
        return next(f for f in self.files if f.path == path)


def new_contribution_id() -> str:
    return f"NLD-{datetime.now(timezone.utc):%Y%m%d}-{secrets.token_hex(4)}"


def _private_key(system) -> str:
    return "private-" + _sha(_canon(system.to_dict()))[:10]


def _features(system, vary) -> dict:
    from .assistant.recommend import system_features
    try:
        F = system_features(system, [v for v in vary if v in system.params])
        return {"n_states": F.n_states, "n_params": len(system.params), "polynomial": F.polynomial,
                "degree": F.degree, "odd_symmetric": F.odd_symmetric, "oscillatory": F.oscillatory, "stiff": F.stiff}
    except Exception:  # noqa: BLE001
        return {"n_states": system.n, "n_params": len(system.params)}


def _rename(obj, mapping: dict):
    """Replace state and parameter names in keys and string values (for private systems)."""
    if isinstance(obj, dict):
        return {mapping.get(k, k): _rename(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rename(v, mapping) for v in obj]
    if isinstance(obj, str):
        return mapping.get(obj, obj)
    return obj


def environment() -> dict:
    """Software and hardware versions (no user name, computer name or folders)."""
    env = {"nldlab": __version__, "python": platform.python_version(), "os": f"{platform.system()} {platform.release()}"}
    for mod in ("numpy", "scipy", "torch"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            pass
    try:
        import torch
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["cuda"] = torch.version.cuda
    except Exception:  # noqa: BLE001
        pass
    return env


def _safe_model_bytes(path: Path) -> bytes:
    """The model file in the safe format (re-saved if it is an older NLD-Lab file)."""
    import tempfile

    import torch

    from .models import load_model, save_model
    try:
        torch.load(path, map_location="cpu", weights_only=True)
        return path.read_bytes()
    except Exception:  # noqa: BLE001
        with tempfile.TemporaryDirectory() as d:
            return save_model(load_model(path, trusted=True), Path(d) / "m.pt").read_bytes()


def _analysis_run_ids(job: Path, data: dict) -> list[int]:
    ids = data.get("run_ids")
    if not ids:
        ids = [int(k.split(":")[0]) for k in data.get("models", {}) if k.split(":")[0].isdigit()]
    return [int(i) for i in ids]


def plan_contribution(reg, jobs_dir, selection: Selection, contributor: Contributor | None = None,
                      contribution_id: str | None = None) -> Plan:
    """Everything that would be sent, file by file, for the person to preview."""
    contributor = contributor or Contributor()
    cid = contribution_id or new_contribution_id()
    runs = {r["id"]: r for r in reg.runs()}
    missing = [i for i in selection.run_ids if i not in runs]
    if missing:
        raise ValueError(f"no runs with ids {missing}")
    files: list[PlannedFile] = []
    warnings: list[str] = []

    def add(path, description, data=None, source=None):
        if data is not None and not isinstance(data, bytes):
            data = json.dumps(data, indent=1, default=str).encode()
        size = len(data) if data is not None else Path(source).stat().st_size
        files.append(PlannedFile(path, description, data, Path(source) if source else None, size))

    # systems
    by_system: dict[str, list[dict]] = {}
    for rid in selection.run_ids:
        by_system.setdefault(runs[rid]["system"], []).append(runs[rid])
    sys_keys, renames, n_private = {}, {}, 0
    for name, rs in by_system.items():
        system = reg.system_for_run(rs[0]["id"])
        vary = sorted({v for r in rs for v in (reg.dataset_info(r["dataset_id"]).get("vary") or [])})
        private = name in selection.private_systems
        if private:
            n_private += 1
            key = _private_key(system)
            renames[name] = {**{s: f"x{i + 1}" for i, s in enumerate(system.states)},
                             **{p: f"p{i + 1}" for i, p in enumerate(system.params)}, name: key}
            card = {"system": key, "private": True, "features": _features(system, vary),
                    "varied_params": [renames[name][v] for v in vary]}
            add(f"systems/{key}.json", "system kept private: structure only (no equations or names)", card)
        else:
            key = name
            renames[name] = {}
            card = {"system": key, "private": False, "definition": system.to_dict(),
                    "equations": system.equations_text(), "features": _features(system, vary), "varied_params": vary}
            add(f"systems/{key}.json", "system: equations, parameters, ranges and region", card)
        sys_keys[name] = key

    # runs
    n_models = 0
    for rid in selection.run_ids:
        r = runs[rid]
        private = r["system"] in selection.private_systems
        info = reg.dataset_info(r["dataset_id"])
        meta = info.get("meta") or {}
        data = {"n_chunks": info.get("n_chunks"), "chunk_len": info.get("chunk_len"), "dt": info.get("dt"),
                "sampling": info.get("sampling"), "varied": info.get("vary"), "seed": meta.get("seed", 0),
                "p_ranges": meta.get("p_ranges"), "dropped": meta.get("dropped")}
        exp, _, mname = r["tag"].rpartition(":")
        rec = {"run": rid, "experiment": exp or r["tag"], "model_name": mname or r["kind"], "kind": r["kind"],
               "system": sys_keys[r["system"]], "created": r["created"], "data": data, "hparams": r["hparams"],
               "n_params": r["n_params"], "train_seed": r["seed"], "train_config": r["train_config"],
               "metrics": r["metrics"], "train_seconds": r["train_seconds"],
               "device_type": "gpu" if str(r.get("device", "")).startswith("cuda") else "cpu"}
        if private:
            rec = _rename(rec, renames[r["system"]])
            rec["experiment"] = f"experiment-{_sha(rec['experiment'].encode())[:6]}"
            if r["kind"] == "sindy":       # SINDy settings name the states and parameters
                rec["hparams"] = {k: v for k, v in rec["hparams"].items() if k not in ("state_names", "param_names")}
        folder = f"runs/run{rid:05d}_{r['kind']}"
        add(f"{folder}/run.json", "trained model: architecture, training settings, data settings, scores", rec)
        hist = reg.resolve(r["history_path"])
        if selection.include_curves and hist.exists():
            add(f"{folder}/history.json", "learning curves", hist.read_bytes())
        model_path = reg.resolve(r["model_path"])
        if selection.include_models and not private and model_path.exists():
            add(f"{folder}/model.pt", "trained model weights (PyTorch, safe format)", _safe_model_bytes(model_path))
            n_models += 1

    # analyses whose models are all selected
    n_analyses = 0
    selected = set(selection.run_ids)
    jobs_dir = Path(jobs_dir) if jobs_dir else None
    for job in sorted(jobs_dir.glob("analyse_*")) if jobs_dir and jobs_dir.exists() else []:
        f = job / "scorecard.json"
        if not f.exists():
            continue
        try:
            sc = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        ids = _analysis_run_ids(job, sc)
        if not ids or not set(ids) <= selected:
            continue
        systems = {runs[i]["system"] for i in ids}
        private = bool(systems & selection.private_systems)
        n_analyses += 1
        folder = f"analyses/{job.name}"
        if private:
            mapping = {}
            for s_ in systems:
                mapping.update(renames[s_])
            add(f"{folder}/scorecard.json", "scores of each model (true bifurcations left out: private system)",
                _rename({"run_ids": ids, "models": {k: {"metrics": v.get("metrics", {})}
                                                    for k, v in sc.get("models", {}).items()},
                         "thresholds": sc.get("thresholds")}, mapping))
        else:
            add(f"{folder}/scorecard.json", "truth vs models: bifurcation points and scores", sc | {"run_ids": ids})
            if selection.include_figures and (job / "comparison.png").exists():
                add(f"{folder}/comparison.png", "comparison figure", source=job / "comparison.png")

    # datasets
    n_datasets = 0
    if selection.include_datasets:
        seen = set()
        for rid in selection.run_ids:
            r = runs[rid]
            if r["system"] in selection.private_systems or r["dataset_id"] in seen:
                continue
            seen.add(r["dataset_id"])
            p = reg.resolve(reg.dataset_info(r["dataset_id"])["path"])
            for suffix in (".npz", ".json"):
                q = p.with_suffix(suffix)
                if q.exists():
                    add(f"datasets/{q.name}", "training data (trajectory chunks)" if suffix == ".npz"
                        else "training data settings", source=q)
            n_datasets += 1

    if selection.include_environment:
        add("environment.json", "software versions and GPU model (no user or computer names)", environment())

    summary = {"systems": len(by_system), "private_systems": n_private, "runs": len(selection.run_ids),
               "model_files": n_models, "analyses": n_analyses, "datasets": n_datasets}
    plan = Plan(cid, files, summary, contributor, warnings)
    limit = config()["max_email_mb"] * 1e6
    if plan.total_bytes > limit:
        warnings.append(f"The contribution is about {plan.total_bytes / 1e6:.0f} MB, more than most email services "
                        f"accept ({limit / 1e6:.0f} MB). Leave out the training data (it can be regenerated from "
                        "its settings and seed), or send the zip through a file-sharing link instead.")
    return plan


# ---------------------------------------------------------------- the bundle and the receipt
README = """NLD-Lab contribution {cid}

Results shared with the NLD-Lab maintainer for the {dataset} and scientific publication,
under the license {license}. See manifest.json for the consent record and file checksums.

systems/      system definitions (or, for private systems, their structure only)
runs/         one folder per trained model: settings, scores, learning curves, weights (model.pt)
analyses/     scorecards comparing the models with the true system
datasets/     training data, if included (numpy .npz)
environment.json  software versions and GPU model

Model files open safely with torch.load(path, weights_only=True), or nldlab.models.load_model(path).
"""


@dataclass
class Receipt:
    contribution_id: str
    folder: Path
    zip_path: Path
    zip_sha256: str
    withdrawal_key: str
    manifest: dict
    email_to: str
    subject: str
    body: str

    def mailto(self) -> str:
        return f"mailto:{self.email_to}?subject={quote(self.subject)}&body={quote(self.body)}"

    def withdrawal_email(self) -> tuple[str, str]:
        subject = f"NLD-Lab withdrawal request {self.contribution_id}"
        body = (f"Dear {config()['maintainer_name']},\n\nPlease remove my contribution {self.contribution_id} from "
                f"the NLD-Lab collection and from future versions of the {config()['dataset_name']}.\n\n"
                f"Contribution: {self.contribution_id}\nWithdrawal key: {self.withdrawal_key}\n\nThank you.\n")
        return subject, body

    def withdrawal_mailto(self) -> str:
        s, b = self.withdrawal_email()
        return f"mailto:{self.email_to}?subject={quote(s)}&body={quote(b)}"

    def to_dict(self) -> dict:
        return {"contribution_id": self.contribution_id, "zip": self.zip_path.name, "zip_sha256": self.zip_sha256,
                "withdrawal_key": self.withdrawal_key, "email_to": self.email_to, "subject": self.subject,
                "body": self.body, "manifest": self.manifest}

    @classmethod
    def load(cls, folder: Path) -> "Receipt":
        d = json.loads((Path(folder) / "receipt.json").read_text(encoding="utf-8"))
        return cls(d["contribution_id"], Path(folder), Path(folder) / d["zip"], d["zip_sha256"], d["withdrawal_key"],
                   d["manifest"], d["email_to"], d["subject"], d["body"])


def write_contribution(plan: Plan, out_dir, license: str, consent: list[str]) -> Receipt:
    """Write the zip and the local receipt. consent must list every item in CONSENT_ITEMS."""
    if license not in LICENSES:
        raise ValueError(f"license must be one of {list(LICENSES)}")
    if sorted(consent) != sorted(CONSENT_ITEMS):
        raise ValueError("all consent items must be accepted before a contribution is prepared")
    if not any(f.path.startswith("runs/") for f in plan.files):
        raise ValueError("nothing selected")
    cfg = config()
    cid = plan.contribution_id
    key = secrets.token_urlsafe(16)
    contents = {f.path: f.content() for f in plan.files}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest = {
        "schema": SCHEMA, "contribution_id": cid, "created": now, "nldlab_version": __version__,
        "recipient": cfg["maintainer_email"], "dataset": cfg["dataset_name"], "license": license,
        "credit": "dataset citation (contributor list of the dataset, if a name is given)",
        "contributor": plan.contributor.record(), "note": plan.contributor.note.strip(),
        "consent": {"policy_version": cfg["policy_version"], "policy_sha256": _sha(policy_text(cfg).encode()),
                    "items": list(CONSENT_ITEMS), "accepted_at": now},
        "contents": plan.summary,
        "files": {p: {"sha256": _sha(b), "bytes": len(b)} for p, b in contents.items()},
        "withdrawal_key_sha256": _sha(key.encode()),
    }
    readme = README.format(cid=cid, dataset=cfg["dataset_name"], license=license)
    folder = Path(out_dir) / cid
    folder.mkdir(parents=True, exist_ok=True)
    zip_path = folder / f"{cid}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{cid}/manifest.json", json.dumps(manifest, indent=1))
        z.writestr(f"{cid}/README.txt", readme)
        for p, b in contents.items():
            z.writestr(f"{cid}/{p}", b)
    zip_sha = _sha(zip_path.read_bytes())

    who = plan.contributor.record()
    credit = ", ".join(v for k, v in who.items() if k != "anonymous") or "anonymous"
    s = plan.summary
    parts = [f"{s['runs']} trained model(s)", f"{s['systems']} system(s)"
             + (f" ({s['private_systems']} kept private)" if s["private_systems"] else ""),
             f"{s['analyses']} analysis/analyses"] + ([f"{s['datasets']} dataset(s)"] if s["datasets"] else [])
    subject = f"NLD-Lab data contribution {cid}"
    body = (f"Dear {cfg['maintainer_name']},\n\n"
            f"I would like to contribute results to the {cfg['dataset_name']}. The file {cid}.zip is attached.\n\n"
            f"Contribution: {cid}\nContents: {', '.join(parts)}\nLicense: {license}\nCredit: {credit}\n"
            f"File SHA-256: {zip_sha}\n\n"
            f"I accepted the NLD-Lab data sharing policy (version {cfg['policy_version']}) in the app.\n"
            + (f"\nNote: {plan.contributor.note.strip()}\n" if plan.contributor.note.strip() else "")
            + "\nBest regards,\n" + (who.get("name", "") + "\n"))
    receipt = Receipt(cid, folder, zip_path, zip_sha, key, manifest, cfg["maintainer_email"], subject, body)
    (folder / "receipt.json").write_text(json.dumps(receipt.to_dict(), indent=1), encoding="utf-8")
    (folder / "email.txt").write_text(f"To: {receipt.email_to}\nSubject: {subject}\n\n{body}", encoding="utf-8")
    return receipt


def list_receipts(out_dir) -> list[Receipt]:
    out = []
    for f in sorted(Path(out_dir).glob("*/receipt.json"), reverse=True):
        try:
            out.append(Receipt.load(f.parent))
        except (OSError, KeyError, json.JSONDecodeError):
            continue
    return out


def show_in_file_manager(path: Path) -> None:
    """Open the folder holding a file (the app runs on this computer)."""
    import subprocess
    import sys
    path = Path(path)
    if sys.platform.startswith("win"):
        subprocess.Popen(["explorer", "/select,", str(path)])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path.parent)])


def valid_orcid(orcid: str) -> bool:
    return not orcid or bool(re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", orcid.strip()))


__all__ = ["CONSENT_ITEMS", "LICENSES", "Contributor", "Plan", "Receipt", "Selection", "config", "environment",
           "list_receipts", "new_contribution_id", "plan_contribution", "policy_text", "show_in_file_manager",
           "valid_orcid", "write_contribution"]

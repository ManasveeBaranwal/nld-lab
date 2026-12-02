"""Everything about one system in one place: list it, export it as a zip, import such a zip.

A project zip (made by export_project) holds plain, safe files only:

    manifest.json              format, NLD-Lab project version, what is inside
    system.json                the definition (equations, values, ranges, region)
    analysis/summary.json      the facts of "Analyse everything" (critical values, equilibria, bifurcations, basins)
    analysis/*.csv, *.png/pdf  bifurcation diagrams, two-parameter diagram, basins: tables and figures
    models/<run>/model.pt      trained models (tensors only; loaded with weights_only)
    models/<run>/run.json      architecture, training settings, metrics, learning curves
    datasets/<id>.npz/.json    the training data (optional; can be large)
    scorecards/<job>/...       scorecards and comparison figures
    chat.json                  the assistant conversation about this system
    first_look*.json           the first look (and the AI's reading of the model), signs.json the confirmed signs

Importing never unpickles anything: the analysis is recomputed on this computer (one click), models are
checked by loading them with torch weights_only=True, and data arrays are read with allow_pickle=False.
"""
from __future__ import annotations

import io
import json
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

from .project import Project, fingerprint, summarise
from .systems import ODESystem

FORMAT = "nldlab-project"
VERSION = 1
MAX_FILES = 2000
MAX_UNPACKED = 4 * 1024 ** 3          # 4 GB
_SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_name(name: str) -> str:
    return _SAFE_NAME.sub("_", name).strip("._") or "system"


# ------------------------------------------------------------------ what a project holds
def project_system(root, name: str) -> ODESystem | None:
    f = Path(root) / "projects" / name / "system.json"
    if f.exists():
        try:
            return ODESystem.from_dict(json.loads(f.read_text()))
        except Exception:  # noqa: BLE001
            return None
    from .systems import get_system, list_systems
    return get_system(name) if name in list_systems() else None


def scorecard_jobs(root, run_ids) -> list[Path]:
    """Model-analysis job folders whose models all belong to run_ids."""
    ids, out = set(run_ids), []
    jobs = Path(root) / "jobs"
    for job in sorted(jobs.glob("analyse_*"), reverse=True) if jobs.exists() else []:
        f = job / "scorecard.json"
        if not f.exists():
            continue
        try:
            sc = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        rids = sc.get("run_ids") or [int(k.split(":")[0]) for k in sc.get("models", {}) if k.split(":")[0].isdigit()]
        if rids and set(rids) <= ids:
            out.append(job)
    return out


def contents(root, reg, name: str) -> dict:
    """What is stored for one system."""
    system = project_system(root, name)
    proj = Project(root, name)
    runs = [r for r in reg.runs() if r["system"] == name]
    ds_ids = sorted({r["dataset_id"] for r in runs if r["dataset_id"] is not None})
    cards = scorecard_jobs(root, [r["id"] for r in runs])
    status = proj.analysis_status(system) if system is not None else "none"
    files = [p for p in proj.dir.rglob("*") if p.is_file()] if proj.dir.exists() else []
    stamp = max((p.stat().st_mtime for p in files), default=0.0)
    for r in runs:
        stamp = max(stamp, time.mktime(time.strptime(r["created"][:19], "%Y-%m-%dT%H:%M:%S")) if r.get("created") else 0)
    return {"name": name, "system": system, "analysis": status, "runs": runs, "datasets": ds_ids,
            "scorecards": cards, "chat": len(proj.load_chat()), "imported": proj.imported_from(),
            "updated": time.strftime("%Y-%m-%d %H:%M", time.localtime(stamp)) if stamp else ""}


# ------------------------------------------------------------------ export
def _analysis_files(system: ODESystem, res: dict, figures: bool) -> dict[str, bytes | str]:
    from .export import basins_tables, cycles_table, diagram_tables, figure_bytes, two_param_tables

    files: dict[str, bytes | str] = {}

    def tables(prefix: str, tabs: dict) -> None:
        for k, df in tabs.items():
            if df is not None and len(df):
                files[f"analysis/{prefix}_{k}.csv"] = df.to_csv(index=False)

    def fig(prefix: str, f) -> None:
        if figures:
            import matplotlib.pyplot as plt
            files[f"analysis/{prefix}.png"] = figure_bytes(f, "png")
            files[f"analysis/{prefix}.pdf"] = figure_bytes(f, "pdf")
            plt.close(f)

    if figures:
        import matplotlib
        matplotlib.use("Agg")
    from .plotting import apply_style, plot_basins, plot_diagram_1d, plot_two_param
    apply_style()
    for p, item in (res.get("one_param") or {}).items():
        tables(f"diagram_{p}", diagram_tables(item["diagram"], system.states))
        if item.get("cycles"):
            files[f"analysis/diagram_{p}_cycles.csv"] = cycles_table(item["cycles"], p, system.states).to_csv(index=False)
        if figures:
            fig(f"diagram_{p}", plot_diagram_1d(item["diagram"], coord=0, cycles=item.get("cycles")).figure)
    two = res.get("two_param")
    if two:
        r = two["result"]
        tables(f"two_param_{r.p1}_{r.p2}", two_param_tables(r, two.get("lpc")))
        if figures:
            fig(f"two_param_{r.p1}_{r.p2}", plot_two_param(r, lpc=two.get("lpc")).figure)
    b = res.get("basins")
    if b:
        tables("basins", basins_tables(b["map"]))
        if figures:
            fig("basins", plot_basins(b["map"]).figure)
    if res.get("exact"):
        files["analysis/exact.txt"] = str(res["exact"])
    return files


README = """NLD-Lab project: {name}
Exported {created} (NLD-Lab project format {version}).

{equations}

Inside
  system.json          the definition: open it in NLD-Lab, or read it as JSON
  analysis/            exact analysis, critical parameter values, bifurcation diagrams (CSV tables{figs})
  models/              {n_models} trained model(s): model.pt (PyTorch tensors) + run.json (settings, metrics, curves)
  datasets/            {n_data} training dataset(s){data_note}
  scorecards/          {n_cards} comparison(s) of models against the true bifurcations
  chat.json            {n_chat} assistant message(s)

Open in NLD-Lab: Projects page > Import a project. The analysis is recomputed there.
"""


def export_project(root, reg, name: str, include_data: bool = True, figures: bool = True,
                   include_chat: bool = True) -> bytes:
    info = contents(root, reg, name)
    system = info["system"]
    if system is None:
        raise ValueError(f"No definition stored for {name}")
    proj = Project(root, name)
    files: dict[str, bytes | str] = {"system.json": json.dumps(system.to_dict(), indent=1)}

    res = proj.load_analysis()
    if res:
        summ = summarise(res)
        summ["current"] = res.get("fingerprint") == fingerprint(system)
        files["analysis/summary.json"] = json.dumps(summ, indent=1, default=str)
        files.update(_analysis_files(system, res, figures))

    models = []
    for r in info["runs"]:
        folder = f"models/run{r['id']:05d}_{r['kind']}"
        mp = reg.resolve(r["model_path"])
        if not mp.exists():
            continue
        files[f"{folder}/model.pt"] = mp.read_bytes()
        hp = reg.resolve(r["history_path"]) if r.get("history_path") else None
        files[f"{folder}/run.json"] = json.dumps(
            {**r, "history": json.loads(hp.read_text()) if hp and hp.exists() else {}}, indent=1, default=str)
        models.append(r["id"])

    data = []
    if include_data:
        for did in info["datasets"]:
            try:
                row = reg.dataset_info(did)
            except KeyError:
                continue
            p = reg.resolve(row["path"])
            npz, meta = p.with_suffix(".npz"), p.with_suffix(".json")
            if npz.exists() and meta.exists():
                files[f"datasets/{did:05d}.npz"] = npz.read_bytes()
                files[f"datasets/{did:05d}.json"] = meta.read_bytes()
                data.append(did)

    for job in info["scorecards"]:
        for f in job.iterdir():
            if f.is_file() and f.suffix in (".json", ".csv", ".txt", ".png", ".pdf") and f.name != "status.json":
                files[f"scorecards/{job.name}/{f.name}"] = f.read_bytes()

    from .analysis.firstlook import equations_key, look_key
    from .jobs import load_look, look_path
    signs = proj.load_json("signs") or None
    look = load_look(root, look_key(system, signs))
    if look:
        files["first_look.json"] = json.dumps(look, indent=1)
    ai = look_path(root, "ai_" + equations_key(system))
    if ai.exists():
        files["first_look_ai.json"] = ai.read_bytes()
    if signs:
        files["signs.json"] = json.dumps(signs)

    chat = proj.load_chat() if include_chat else []
    if chat:
        files["chat.json"] = json.dumps(chat, indent=1)

    created = time.strftime("%Y-%m-%d %H:%M")
    files["manifest.json"] = json.dumps({
        "format": FORMAT, "version": VERSION, "name": name, "fingerprint": fingerprint(system), "created": created,
        "models": models, "datasets": data, "scorecards": [j.name for j in info["scorecards"]],
        "analysis": bool(res), "chat": len(chat)}, indent=1)
    eqs = "\n".join(f"  d{st}/dt = {f}" for st, f in system.to_dict()["equations"].items())
    files["README.txt"] = README.format(
        name=name, created=created, version=VERSION, equations=eqs, figs=" and figures" if figures else "",
        n_models=len(models), n_data=len(data), n_cards=len(info["scorecards"]), n_chat=len(chat),
        data_note="" if include_data else " (left out of this export)")

    buf = io.BytesIO()
    prefix = safe_name(name)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr(f"{prefix}/{k}", v)
    return buf.getvalue()


# ------------------------------------------------------------------ import
class ProjectImportError(ValueError):
    pass


def _members(z: zipfile.ZipFile) -> tuple[str, dict[str, zipfile.ZipInfo]]:
    infos = [i for i in z.infolist() if not i.is_dir()]
    if len(infos) > MAX_FILES:
        raise ProjectImportError(f"too many files ({len(infos)})")
    if sum(i.file_size for i in infos) > MAX_UNPACKED:
        raise ProjectImportError("too large when unpacked")
    tops = {i.filename.split("/")[0] for i in infos}
    if len(tops) != 1:
        raise ProjectImportError("not an NLD-Lab project zip (expected one top folder)")
    top = tops.pop()
    out = {}
    for i in infos:
        rel = i.filename[len(top) + 1:]
        parts = rel.split("/")
        if not rel or rel.startswith("/") or ".." in parts or "\\" in rel or ":" in rel:
            raise ProjectImportError(f"unsafe path in zip: {i.filename}")
        out[rel] = i
    return top, out


def read_manifest(data: bytes) -> dict:
    """The manifest and definition of a project zip, without importing anything."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        _, m = _members(z)
        if "manifest.json" not in m or "system.json" not in m:
            raise ProjectImportError("not an NLD-Lab project zip (manifest.json or system.json missing)")
        man = json.loads(z.read(m["manifest.json"]))
        if man.get("format") != FORMAT:
            raise ProjectImportError("not an NLD-Lab project zip (wrong format)")
        if int(man.get("version", 0)) > VERSION:
            raise ProjectImportError("made by a newer NLD-Lab; update to import it")
        system = ODESystem.from_dict(json.loads(z.read(m["system.json"])))
        summary = json.loads(z.read(m["analysis/summary.json"])) if "analysis/summary.json" in m else None
        return {"manifest": man, "system": system, "summary": summary}


def _free_name(root, name: str, system: ODESystem) -> str:
    """The name to import under: the same if free or holding the same definition, else name_2, name_3..."""
    base = safe_name(name)
    cand, k = base, 1
    while True:
        existing = project_system(root, cand)
        if existing is None and not (Path(root) / "projects" / cand).exists():
            return cand
        if existing is not None and fingerprint(existing) == fingerprint(system):
            return cand
        k += 1
        cand = f"{base}_{k}"


def _renamed(system: ODESystem, name: str) -> ODESystem:
    d = system.to_dict()
    d["name"] = name
    return ODESystem.from_dict(d)


def import_project(root, reg, data: bytes, name: str | None = None) -> dict:
    """Add a project zip to this computer. Returns {'name', 'models', 'datasets', 'scorecards', 'chat', 'skipped'}."""

    from .data.generate import TrajectoryDataset
    from .models import load_model

    root = Path(root)
    info = read_manifest(data)
    man, system = info["manifest"], info["system"]
    name = _free_name(root, name or man.get("name") or system.name, system)
    if name != system.name:
        system = _renamed(system, name)
    proj = Project(root, name)
    proj.save_system(system)
    sysdir = root / "systems"
    sysdir.mkdir(parents=True, exist_ok=True)
    (sysdir / f"{name}.json").write_text(json.dumps(system.to_dict(), indent=1))
    proj.mark_imported(man)
    skipped, ds_map, run_map, cards = [], {}, {}, []

    with zipfile.ZipFile(io.BytesIO(data)) as z, tempfile.TemporaryDirectory() as tmp:
        _, m = _members(z)
        tmp = Path(tmp)

        # datasets: arrays only (allow_pickle=False), registered under new ids
        for rel in sorted(k for k in m if k.startswith("datasets/") and k.endswith(".npz")):
            old = int(Path(rel).stem)
            meta_rel = rel[:-4] + ".json"
            try:
                if meta_rel not in m:
                    raise ValueError("metadata missing")
                f = tmp / f"d{old}.npz"
                f.write_bytes(z.read(m[rel]))
                (tmp / f"d{old}.json").write_bytes(z.read(m[meta_rel]))
                with np.load(f, allow_pickle=False) as npz:      # closed at once: Windows cannot delete open files
                    arrays = {k: np.array(npz[k]) for k in ("U", "P")}
                meta = json.loads((tmp / f"d{old}.json").read_text())
                if not isinstance(meta, dict):
                    raise ValueError("bad metadata")
                meta["system"] = name
                if isinstance(meta.get("meta"), dict) and "system_def" in meta["meta"]:
                    meta["meta"]["system_def"] = system.to_dict()
                ds = TrajectoryDataset(U=np.asarray(arrays["U"], dtype=float), P=np.asarray(arrays["P"], dtype=float),
                                       **meta)
                ds_map[old] = reg.add_dataset(ds)
            except Exception as exc:  # noqa: BLE001
                skipped.append(f"{rel}: {exc}")

        # models: loaded with weights_only=True before they are registered
        for rel in sorted(k for k in m if k.startswith("models/") and k.endswith("/run.json")):
            folder = rel[: -len("run.json")]
            try:
                run = json.loads(z.read(m[rel]))
                if folder + "model.pt" not in m:
                    raise ValueError("model.pt missing")
                f = tmp / "model.pt"
                f.write_bytes(z.read(m[folder + "model.pt"]))
                load_model(f, map_location="cpu", trusted=False)         # refuses anything but tensors
                run_map[int(run["id"])] = reg.import_run(run, f, name, ds_map.get(run.get("dataset_id")))
            except Exception as exc:  # noqa: BLE001
                skipped.append(f"{folder}: {exc}")

        # scorecards: plain files; run ids renumbered to this computer's
        jobs = root / "jobs"
        groups: dict[str, list[str]] = {}
        for rel in m:
            if rel.startswith("scorecards/") and rel.count("/") == 2:
                groups.setdefault(rel.split("/")[1], []).append(rel)
        for job, rels in sorted(groups.items()):
            try:
                sc = json.loads(z.read(m[f"scorecards/{job}/scorecard.json"]))
                rids = sc.get("run_ids") or []
                if not rids or any(int(r) not in run_map for r in rids):
                    raise ValueError("its models were not imported")
                sc["run_ids"] = [run_map[int(r)] for r in rids]
                sc["models"] = {(f"{run_map[int(k.split(':')[0])]}:{k.split(':', 1)[1]}"
                                 if k.split(":")[0].isdigit() and int(k.split(":")[0]) in run_map else k): v
                                for k, v in (sc.get("models") or {}).items()}
                dest = jobs / f"analyse_imported_{name}_{safe_name(job)}"
                if dest.exists():
                    shutil.rmtree(dest)
                dest.mkdir(parents=True)
                for rel in rels:
                    fn = Path(rel).name
                    if Path(fn).suffix not in (".json", ".csv", ".txt", ".png", ".pdf") or fn == "status.json":
                        continue
                    (dest / fn).write_bytes(z.read(m[rel]))
                (dest / "scorecard.json").write_text(json.dumps(sc, indent=1))
                (dest / "status.json").write_text(json.dumps({
                    "kind": "analyse", "state": "done", "progress": 1.0, "step": f"imported with project {name}",
                    "started": man.get("created", ""), "results": {"out": str(dest)}}, indent=1))
                cards.append(dest.name)
            except Exception as exc:  # noqa: BLE001
                skipped.append(f"scorecards/{job}: {exc}")

        chat = []
        if "chat.json" in m:
            try:
                raw = json.loads(z.read(m["chat.json"]))
                chat = [{"role": c["role"], "content": str(c["content"])} for c in raw
                        if isinstance(c, dict) and c.get("role") in ("user", "assistant")]
                proj.save_chat(chat)
            except Exception as exc:  # noqa: BLE001
                skipped.append(f"chat.json: {exc}")
        if info["summary"]:
            (proj.dir / "imported_summary.json").write_text(json.dumps(info["summary"], indent=1))
        # first look: plain JSON, filed under the key this computer computes for the definition
        from .analysis.firstlook import equations_key, look_key
        from .jobs import look_path
        signs = None
        if "signs.json" in m:
            try:
                raw = json.loads(z.read(m["signs.json"]))
                signs = {p: v for p, v in raw.items() if p in system.params and v in ("positive", "negative")} or None
                if signs:
                    proj.save_json("signs", signs)
            except (json.JSONDecodeError, AttributeError):
                skipped.append("signs.json: not readable")
        for rel, dest in (("first_look.json", look_path(root, look_key(system, signs))),
                          ("first_look_ai.json", look_path(root, "ai_" + equations_key(system)))):
            if rel in m:
                try:
                    obj = json.loads(z.read(m[rel]))
                    if not isinstance(obj, dict):
                        raise ValueError("not an object")
                    if rel == "first_look.json":
                        obj["key"] = dest.stem
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(json.dumps(obj, indent=1))
                except (json.JSONDecodeError, ValueError) as exc:
                    skipped.append(f"{rel}: {exc}")

    return {"name": name, "system": system, "models": list(run_map.values()), "datasets": list(ds_map.values()),
            "scorecards": cards, "chat": len(chat), "skipped": skipped,
            "analysis_in_zip": bool(man.get("analysis"))}


def delete_project(root, reg, name: str, models: bool = False) -> None:
    """Remove a project's folder (definition, analysis, chat). With models=True also its models and scorecards."""
    root = Path(root)
    if models:
        info = contents(root, reg, name)
        for job in info["scorecards"]:
            shutil.rmtree(job, ignore_errors=True)
        for r in info["runs"]:
            reg.delete_run(r["id"])
    shutil.rmtree(root / "projects" / name, ignore_errors=True)
    (root / "systems" / f"{name}.json").unlink(missing_ok=True)

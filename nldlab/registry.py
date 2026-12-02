"""Local registry of datasets and trained models (SQLite + files under runs/).

    runs/registry.sqlite          index of datasets and runs
    runs/datasets/<id>.npz/.json  trajectory data
    runs/models/<run id>/         model.pt, history.json
"""
from __future__ import annotations

import datetime as _dt
import json
import sqlite3
from pathlib import Path

from .data.generate import TrajectoryDataset
from .models import load_model, save_model

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created TEXT, system TEXT, path TEXT, n_chunks INTEGER, chunk_len INTEGER,
    dt REAL, sampling TEXT, vary TEXT, meta TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created TEXT, system TEXT, dataset_id INTEGER, kind TEXT, hparams TEXT, n_params INTEGER,
    seed INTEGER, train_config TEXT, metrics TEXT, model_path TEXT, history_path TEXT,
    device TEXT, train_seconds REAL, tag TEXT
);
"""


def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


class Registry:
    def __init__(self, root="runs"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "registry.sqlite"
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _rel(self, path) -> str:
        """Store paths relative to the registry folder, so the folder can move."""
        path = Path(path)
        try:
            return path.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return str(path)

    def resolve(self, stored: str) -> Path:
        """A stored path as a usable path (also handles entries saved relative to the working folder)."""
        p = Path(stored)
        if p.is_absolute():
            return p
        for cand in (self.root / p, self.root.parent / p, Path.cwd() / p):
            if cand.exists() or cand.with_suffix(".npz").exists():
                return cand
        return self.root / p

    def _conn(self):
        conn = sqlite3.connect(self.db)
        conn.row_factory = sqlite3.Row
        return conn

    # ------------------------------------------------------------ datasets
    def add_dataset(self, ds: TrajectoryDataset) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO datasets (created, system, path, n_chunks, chunk_len, dt, sampling, vary, meta) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (_now(), ds.system, "", ds.n_chunks, ds.chunk_len, ds.dt, json.dumps(ds.sampling),
                 json.dumps(ds.vary), json.dumps({k: v for k, v in ds.meta.items() if k != "system_def"})),
            )
            did = cur.lastrowid
            path = ds.save(self.root / "datasets" / f"{did:05d}_{ds.system}")
            c.execute("UPDATE datasets SET path=? WHERE id=?", (self._rel(path), did))
        return did

    def dataset_info(self, dataset_id: int | None) -> dict:
        if dataset_id is None:
            return {"id": None, "vary": [], "dt": None, "sampling": None, "meta": {}}
        d = dict(self._one("datasets", dataset_id))
        for k in ("sampling", "vary", "meta"):
            d[k] = json.loads(d[k] or "null")
        return d

    def system_for_run(self, run_id: int):
        """The ODESystem a run was trained on (from its dataset's saved definition)."""
        from .systems import ODESystem, get_system

        row = self._one("runs", run_id)
        if row["dataset_id"] is not None:
            try:
                info = self._one("datasets", row["dataset_id"])
                meta_file = self.resolve(info["path"]).with_suffix(".json")
                if meta_file.exists():
                    meta = json.loads(meta_file.read_text()).get("meta", {})
                    if "system_def" in meta:
                        return ODESystem.from_dict(meta["system_def"])
            except KeyError:
                pass
        proj = self.root / "projects" / row["system"] / "system.json"     # e.g. models imported without data
        if proj.exists():
            return ODESystem.from_dict(json.loads(proj.read_text()))
        return get_system(row["system"])

    def load_dataset(self, dataset_id: int) -> TrajectoryDataset:
        row = self._one("datasets", dataset_id)
        return TrajectoryDataset.load(self.resolve(row["path"]))

    # ---------------------------------------------------------------- runs
    def add_run(self, result, system: str, dataset_id: int | None, metrics: dict | None = None, tag: str = "") -> int:
        model = result.model
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO runs (created, system, dataset_id, kind, hparams, n_params, seed, train_config, "
                "metrics, model_path, history_path, device, train_seconds, tag) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (_now(), system, dataset_id, model.kind, json.dumps(model.hparams), model.n_parameters,
                 result.config.get("seed", 0), json.dumps(result.config),
                 json.dumps({"best_val": result.best_val, "epochs": result.epochs_run, **(metrics or {})}),
                 "", "", result.device, result.train_seconds, tag),
            )
            rid = cur.lastrowid
            folder = self.root / "models" / f"{rid:05d}_{model.kind}"
            mpath = save_model(model, folder / "model.pt")
            hpath = folder / "history.json"
            hpath.write_text(json.dumps(result.history))
            c.execute("UPDATE runs SET model_path=?, history_path=? WHERE id=?", (self._rel(mpath), self._rel(hpath), rid))
        return rid

    def import_run(self, run: dict, model_file, system: str, dataset_id: int | None) -> int:
        """Register a model received in a project zip (already checked by loading it with weights_only=True)."""
        import shutil
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO runs (created, system, dataset_id, kind, hparams, n_params, seed, train_config, "
                "metrics, model_path, history_path, device, train_seconds, tag) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (str(run.get("created") or _now()), system, dataset_id, str(run.get("kind", "")),
                 json.dumps(run.get("hparams") or {}), int(run.get("n_params") or 0), int(run.get("seed") or 0),
                 json.dumps(run.get("train_config") or {}), json.dumps(run.get("metrics") or {}), "", "",
                 str(run.get("device", "")), float(run.get("train_seconds") or 0.0), str(run.get("tag", ""))),
            )
            rid = cur.lastrowid
            folder = self.root / "models" / f"{rid:05d}_{run.get('kind', 'model')}"
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(model_file, folder / "model.pt")
            (folder / "history.json").write_text(json.dumps(run.get("history") or {}))
            c.execute("UPDATE runs SET model_path=?, history_path=? WHERE id=?",
                      (self._rel(folder / "model.pt"), self._rel(folder / "history.json"), rid))
        return rid

    def delete_run(self, run_id: int) -> None:
        import shutil
        row = self._one("runs", run_id)
        folder = self.resolve(row["model_path"]).parent if row["model_path"] else None
        with self._conn() as c:
            c.execute("DELETE FROM runs WHERE id=?", (run_id,))
        if folder is not None and folder.is_dir() and folder.parent.name == "models":
            shutil.rmtree(folder, ignore_errors=True)

    def update_metrics(self, run_id: int, **metrics):
        row = self._one("runs", run_id)
        merged = {**json.loads(row["metrics"] or "{}"), **metrics}
        with self._conn() as c:
            c.execute("UPDATE runs SET metrics=? WHERE id=?", (json.dumps(merged), run_id))

    def runs(self, system: str | None = None, kind: str | None = None, tag: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM runs WHERE 1=1", []
        for col, val in (("system", system), ("kind", kind), ("tag", tag)):
            if val is not None:
                q += f" AND {col}=?"
                args.append(val)
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY id", args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k in ("hparams", "train_config", "metrics"):
                d[k] = json.loads(d[k] or "{}")
            out.append(d)
        return out

    def run(self, run_id: int) -> dict:
        """One run as a dict, with hparams, train_config and metrics decoded."""
        d = dict(self._one("runs", run_id))
        for k in ("hparams", "train_config", "metrics"):
            d[k] = json.loads(d[k] or "{}")
        return d

    def datasets(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM datasets ORDER BY id DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k in ("sampling", "vary", "meta"):
                if k in d and isinstance(d[k], str):
                    try:
                        d[k] = json.loads(d[k])
                    except json.JSONDecodeError:
                        pass
            out.append(d)
        return out

    def load_model(self, run_id: int):
        return load_model(self.resolve(self._one("runs", run_id)["model_path"]), trusted=True)  # our own files

    def history(self, run_id: int) -> dict:
        return json.loads(self.resolve(self._one("runs", run_id)["history_path"]).read_text())

    def _one(self, table: str, rid: int):
        with self._conn() as c:
            row = c.execute(f"SELECT * FROM {table} WHERE id=?", (rid,)).fetchone()
        if row is None:
            raise KeyError(f"No {table[:-1]} with id {rid}")
        return row

    def table(self, system: str | None = None, tag: str | None = None) -> str:
        """Plain-text table of runs."""
        rows = self.runs(system=system, tag=tag)
        head = f"{'id':>4}  {'kind':<11} {'params':>8} {'seed':>4} {'val MSE':>10} {'epochs':>6} {'time':>8}  {'device':<6} tag"
        lines = [head, "-" * len(head)]
        for r in rows:
            m = r["metrics"]
            lines.append(f"{r['id']:>4}  {r['kind']:<11} {r['n_params']:>8} {r['seed']:>4} "
                         f"{m.get('best_val', float('nan')):>10.3e} {m.get('epochs', 0):>6} "
                         f"{r['train_seconds']:>7.1f}s  {r['device']:<6} {r['tag']}")
        return "\n".join(lines)

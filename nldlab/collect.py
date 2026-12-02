"""For the maintainer: turn contribution zips received by email into tables for the paper and the dataset.

    collect("contributions_inbox", "contributions_db")      # check, file and tabulate every zip
    withdraw("contributions_db", "NLD-20261130-1a2b3c4d", "<withdrawal key>")

Received files come from other people, so they are handled defensively: zips are read in memory and never
extracted, paths and sizes are checked, every file must match the checksum in the manifest, and only JSON is
parsed. Model files are never loaded here (if you load one later, nldlab.models.load_model opens it in
PyTorch's safe mode).
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

CID = re.compile(r"^NLD-\d{8}-[0-9a-f]{8}$")
LIMITS = {"zip_bytes": 1_000_000_000, "members": 5000, "total_bytes": 2_000_000_000, "ratio": 200,
          "json_bytes": 20_000_000}
REQUIRED = ("schema", "contribution_id", "created", "license", "contributor", "consent", "contents", "files",
            "withdrawal_key_sha256")


class BundleError(ValueError):
    pass


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_bundle(path) -> dict:
    """Check a contribution zip and return its manifest and parsed JSON files. Raises BundleError."""
    path = Path(path)
    if path.stat().st_size > LIMITS["zip_bytes"]:
        raise BundleError("file too large")
    try:
        z = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise BundleError("not a zip file") from None
    with z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        if not infos or len(infos) > LIMITS["members"]:
            raise BundleError("empty, or too many files")
        if sum(i.file_size for i in infos) > LIMITS["total_bytes"]:
            raise BundleError("too large when unpacked")
        tops = set()
        for i in infos:
            n = i.filename
            parts = n.split("/")
            if n.startswith(("/", "\\")) or "\\" in n or ":" in n or ".." in parts or len(parts) < 2:
                raise BundleError(f"unsafe file name {n!r}")
            if i.compress_size and i.file_size > 1_000_000 and i.file_size / i.compress_size > LIMITS["ratio"]:
                raise BundleError(f"suspicious compression in {n!r}")
            tops.add(parts[0])
        if len(tops) != 1:
            raise BundleError("expected one top folder")
        cid = tops.pop()
        if not CID.match(cid):
            raise BundleError(f"unexpected folder name {cid!r}")
        names = {i.filename[len(cid) + 1:]: i for i in infos}
        if "manifest.json" not in names or names["manifest.json"].file_size > LIMITS["json_bytes"]:
            raise BundleError("no manifest")
        try:
            manifest = json.loads(z.read(names["manifest.json"]))
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise BundleError("manifest is not valid JSON") from None
        missing = [k for k in REQUIRED if k not in manifest]
        if missing:
            raise BundleError(f"manifest lacks {missing}")
        if manifest["schema"] != 1:
            raise BundleError(f"unknown schema {manifest['schema']}")
        if manifest["contribution_id"] != cid:
            raise BundleError("folder name and contribution ID differ")
        listed = manifest["files"]
        present = set(names) - {"manifest.json", "README.txt"}
        if present != set(listed):
            raise BundleError(f"files differ from the manifest: extra {sorted(present - set(listed))[:5]}, "
                              f"missing {sorted(set(listed) - present)[:5]}")
        parsed = {}
        for rel, meta in listed.items():
            h = hashlib.sha256()
            with z.open(names[rel]) as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != meta.get("sha256"):
                raise BundleError(f"checksum mismatch for {rel}")
            if rel.endswith(".json") and names[rel].file_size <= LIMITS["json_bytes"]:
                try:
                    parsed[rel] = json.loads(z.read(names[rel]))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    raise BundleError(f"{rel} is not valid JSON") from None
    return {"manifest": manifest, "json": parsed, "sha256": _sha(path.read_bytes())}


# ---------------------------------------------------------------- withdrawals
def _withdrawals(out: Path) -> dict:
    f = out / "withdrawals.json"
    return json.loads(f.read_text()) if f.exists() else {}


def withdraw(out, contribution_id: str, key: str) -> str:
    """Record a withdrawal request. If the bundle is filed, the key is checked and the bundle deleted."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    w = _withdrawals(out)
    key_sha = _sha(key.strip().encode())
    bundle = out / "bundles" / f"{contribution_id}.zip"
    if bundle.exists():
        manifest = read_bundle(bundle)["manifest"]
        if manifest["withdrawal_key_sha256"] != key_sha:
            raise ValueError("the withdrawal key does not match this contribution")
        bundle.unlink()
        status = "withdrawn and deleted"
    else:
        status = "recorded; the contribution will be refused if it arrives"
    w[contribution_id] = {"key_sha256": key_sha, "requested": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          "status": status}
    (out / "withdrawals.json").write_text(json.dumps(w, indent=1))
    return status


# ---------------------------------------------------------------- collection
def _flat(prefix: str, d: dict) -> dict:
    return {f"{prefix}{k}": (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in (d or {}).items()}


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys or ["empty"])
        w.writeheader()
        w.writerows(rows)


def collect(inbox, out) -> dict:
    """File every valid zip from the inbox into out/bundles and rebuild all tables. Returns a summary."""
    inbox, out = Path(inbox), Path(out)
    bundles = out / "bundles"
    bundles.mkdir(parents=True, exist_ok=True)
    withdrawn = _withdrawals(out)
    rejected = []
    for zp in sorted(inbox.glob("*.zip")) if inbox.exists() else []:
        try:
            b = read_bundle(zp)
        except BundleError as exc:
            rejected.append({"file": zp.name, "reason": str(exc)})
            continue
        cid = b["manifest"]["contribution_id"]
        if cid in withdrawn:
            if withdrawn[cid]["key_sha256"] == b["manifest"]["withdrawal_key_sha256"]:
                rejected.append({"file": zp.name, "reason": "withdrawn by the contributor"})
                continue
            rejected.append({"file": zp.name, "reason": "a withdrawal was requested with a key that does not match"})
        dest = bundles / f"{cid}.zip"
        if dest.exists() and _sha(dest.read_bytes()) != b["sha256"]:
            rejected.append({"file": zp.name, "reason": f"a different file with ID {cid} is already filed"})
            continue
        if not dest.exists():
            shutil.copy2(zp, dest)

    contributions, contributors, systems, runs, analyses = [], defaultdict(dict), [], [], []
    fingerprints = {}
    for zp in sorted(bundles.glob("*.zip")):
        b = read_bundle(zp)
        m, js = b["manifest"], b["json"]
        cid = m["contribution_id"]
        who = m["contributor"]
        env = js.get("environment.json", {})
        contributions.append({"contribution_id": cid, "created": m["created"], "license": m["license"],
                              "contributor": who.get("name", "anonymous"), "affiliation": who.get("affiliation", ""),
                              "orcid": who.get("orcid", ""), "nldlab_version": m.get("nldlab_version"),
                              "policy_version": m["consent"].get("policy_version"), **m["contents"],
                              "zip_sha256": b["sha256"], "note": m.get("note", "")})
        if who.get("name"):
            c = contributors[(who["name"], who.get("affiliation", ""), who.get("orcid", ""))]
            c.setdefault("contributions", []).append(cid)
            c.setdefault("licenses", set()).add(m["license"])
        for rel, d in js.items():
            if rel.startswith("systems/"):
                systems.append({"contribution_id": cid, "system": d["system"], "private": d["private"],
                                **d.get("features", {}), "varied_params": ", ".join(d.get("varied_params", [])),
                                "equations": "; ".join(d.get("equations", []))})
            elif rel.startswith("runs/") and rel.endswith("/run.json"):
                # values that private renaming does not change: the same run sent twice is counted once
                fp = _sha(json.dumps([d.get("kind"), d.get("n_params"), d.get("train_seed"), d.get("train_seconds"),
                                      (d.get("metrics") or {}).get("val_1step")], default=str).encode())[:16]
                tc = d.get("train_config", {})
                row = {"contribution_id": cid, "run": d["run"], "experiment": d.get("experiment"),
                       "model_name": d.get("model_name"), "kind": d["kind"], "system": d["system"],
                       "varied": ", ".join((d.get("data") or {}).get("varied") or []),
                       **{f"data_{k}": (json.dumps(v) if isinstance(v, (dict, list)) else v)
                          for k, v in (d.get("data") or {}).items() if k != "varied"},
                       "weights": d.get("n_params"), **_flat("hp_", d.get("hparams")),
                       **{k: tc.get(k) for k in ("epochs", "batch_size", "lr", "rollout", "w_eq", "w_jac", "w_far")},
                       "train_seed": d.get("train_seed"), "train_seconds": d.get("train_seconds"),
                       "device_type": d.get("device_type"), "gpu": env.get("gpu", ""),
                       **_flat("", d.get("metrics")), "fingerprint": fp,
                       "duplicate_of": fingerprints.get(fp, "")}
                fingerprints.setdefault(fp, f"{cid}/run{d['run']}")
                runs.append(row)
            elif rel.startswith("analyses/") and rel.endswith("scorecard.json"):
                for name, r in (d.get("models") or {}).items():
                    analyses.append({"contribution_id": cid, "analysis": rel.split("/")[1], "model": name,
                                     **_flat("", {k: v for k, v in (r.get("metrics") or {}).items()})})

    contrib_rows = [{"name": n, "affiliation": a, "orcid": o, "contributions": "; ".join(c["contributions"]),
                     "licenses": ", ".join(sorted(c["licenses"]))} for (n, a, o), c in contributors.items()]
    for name, rows in (("contributions", contributions), ("contributors", contrib_rows), ("systems", systems),
                       ("runs", runs), ("analyses", analyses), ("rejected", rejected)):
        _write_csv(out / f"{name}.csv", rows)

    unique = [r for r in runs if not r["duplicate_of"]]
    by_kind = defaultdict(lambda: [0, 0])
    for r in unique:
        if r.get("phase3_replicates") is not None:
            by_kind[r["kind"]][0] += 1
            by_kind[r["kind"]][1] += bool(r["phase3_replicates"])
    licenses = Counter(c["license"] for c in contributions)
    combined = "CC0-1.0" if contributions and set(licenses) == {"CC0-1.0"} else "CC-BY-4.0"
    summary = {"contributions": len(contributions), "named_contributors": len(contrib_rows),
               "anonymous_contributions": sum(c["contributor"] == "anonymous" for c in contributions),
               "systems": len({(s["system"], s["private"]) for s in systems}),
               "private_systems": sum(bool(s["private"]) for s in systems), "runs": len(runs),
               "unique_runs": len(unique), "rejected": len(rejected), "withdrawn": len(withdrawn),
               "licenses": dict(licenses), "combined_license": combined,
               "replicates_by_kind": {k: {"analysed": a, "replicates": n} for k, (a, n) in sorted(by_kind.items())}}
    lines = [f"# NLD-Lab contributions ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"- contributions: {summary['contributions']} ({summary['anonymous_contributions']} anonymous), "
             f"named contributors: {summary['named_contributors']}",
             f"- systems: {summary['systems']} ({summary['private_systems']} private)",
             f"- trained models: {summary['unique_runs']} unique ({summary['runs']} received)",
             f"- rejected files: {summary['rejected']}, withdrawals: {summary['withdrawn']}",
             f"- licenses: {dict(licenses)}; combined dataset license: {combined}", "",
             "| model kind | analysed | replicates the system |", "| --- | --- | --- |"]
    lines += [f"| {k} | {a} | {n} ({n / a:.0%}) |" for k, (a, n) in sorted(by_kind.items()) if a]
    lines += ["", "Contributor list for the dataset record: contributors.csv. Rejected files and reasons: rejected.csv."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary

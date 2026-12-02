"""A third opinion on the ground truth from AUTO-07p (Doedel et al., https://github.com/auto-07p/auto-07p).

AUTO-07p is the classic Fortran continuation program cited in most bifurcation papers. NLD-Lab compiles
it once (``scripts/build_auto07p.sh``, gfortran from the conda env ``nldlab-auto``), then for each system:

* writes the vector field as a small Fortran file and links it against AUTO's library;
* continues every equilibrium branch in each varied parameter (fold, branch and Hopf points);
* finds the Hopf type from AUTO's first Lyapunov coefficient (AUTO computes it while following a Hopf
  point in a second parameter, so a dummy parameter is used when only one parameter varies);
* for two-dimensional systems, continues the periodic orbits born at each Hopf point (stability, period,
  fold of cycles);
* for two varied parameters, the fold and Hopf curves with Bogdanov-Takens, cusp, Bautin and zero-Hopf
  points, and the fold-of-cycles curve.

The result has the same layout as the BifurcationKit cross-check (``crosscheck.parse``), so the same
comparison code is used for both.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
AUTO_DIR = Path(os.environ.get("NLDLAB_AUTO_DIR", ROOT / "tools" / "auto-07p"))
CONDA_ENV = Path(os.environ.get("NLDLAB_AUTO_ENV", Path.home() / "miniforge3" / "envs" / "nldlab-auto"))

KINDS = {2: "fold", 1: "bp", 3: "hopf", -1: "bt", -2: "cusp", -3: "zh", -32: "gh"}
PERIODIC = {5: "fold", 6: "bp", 7: "pd", 8: "torus"}


class AutoError(RuntimeError):
    pass


# ---------------------------------------------------------------------- availability
def _lib_objects() -> list[Path]:
    return sorted((AUTO_DIR / "lib").glob("*.o"))


def _env_path() -> str:
    extra = [CONDA_ENV / "Library" / "bin", CONDA_ENV / "Library" / "mingw-w64" / "bin", CONDA_ENV]
    return os.pathsep.join(str(p) for p in extra) + os.pathsep + os.environ.get("PATH", "")


def gfortran() -> str | None:
    return shutil.which("gfortran", path=_env_path())


def installed() -> bool:
    return bool(gfortran()) and len(_lib_objects()) >= 20


# ---------------------------------------------------------------------- the Fortran program
def fortran_source(system, n_par: int) -> str:
    """FUNC (the vector field) plus a STPNT that reads the start point from start.txt."""
    from sympy.printing.fortran import fcode

    sub = {s: sp.Symbol(f"U({i + 1})") for i, s in enumerate(system.x_sym)}
    sub.update({s: sp.Symbol(f"PAR({j + 1})") for j, s in enumerate(system.p_sym)})
    body = []
    for i, e in enumerate(system.f_expr):
        code = fcode(sp.sympify(e).xreplace(sub), assign_to=f"F({i + 1})", source_format="free", standard=95)
        body.append("  " + code.replace("\n", "\n  "))
    return f"""SUBROUTINE FUNC(NDIM,U,ICP,PAR,IJAC,F,DFDU,DFDP)
  IMPLICIT NONE
  INTEGER NDIM, IJAC, ICP(*)
  DOUBLE PRECISION U(NDIM), PAR(*), F(NDIM), DFDU(*), DFDP(*)
{chr(10).join(body)}
END SUBROUTINE FUNC

SUBROUTINE STPNT(NDIM,U,PAR,T)
  IMPLICIT NONE
  INTEGER NDIM, I
  DOUBLE PRECISION U(NDIM), PAR(*), T
  OPEN(21, FILE='start.txt', STATUS='old')
  READ(21,*) (U(I), I=1,NDIM)
  READ(21,*) (PAR(I), I=1,{n_par})
  CLOSE(21)
END SUBROUTINE STPNT

SUBROUTINE BCND
END SUBROUTINE BCND
SUBROUTINE ICND
END SUBROUTINE ICND
SUBROUTINE FOPT
END SUBROUTINE FOPT
SUBROUTINE PVLS
END SUBROUTINE PVLS
"""


def build(system, work: Path) -> Path:
    """Compile the system and link it with AUTO's library; returns the program."""
    if not installed():
        raise AutoError("AUTO-07p is not built yet: run scripts\\install_auto07p.bat once.")
    fc = gfortran()
    n_par = len(system.params) + 1          # + a dummy parameter (index n_par) for the Hopf type
    (work / "nld.f90").write_text(fortran_source(system, n_par))
    env = {**os.environ, "PATH": _env_path()}
    flags = dict(cwd=work, env=env, capture_output=True, text=True,
                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    r = subprocess.run([fc, "-O2", "-c", "nld.f90", "-o", "nld.o"], **flags)
    if r.returncode:
        raise AutoError(f"gfortran could not compile the equations: {r.stderr[-600:]}")
    r = subprocess.run([fc, "nld.o", "-o", "nld.exe", *map(str, _lib_objects())], **flags)
    if r.returncode:
        raise AutoError(f"linking with AUTO-07p failed: {r.stderr[-600:]}")
    return work / "nld.exe"


# ---------------------------------------------------------------------- running AUTO
def constants(**c) -> str:
    """An AUTO-07p constants file (keyword form)."""
    def val(v):
        if isinstance(v, dict):
            return "{" + ", ".join(f"{k}: {val(x)}" for k, x in v.items()) + "}"
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(val(x) for x in v) + "]"
        return repr(float(v)) if isinstance(v, float) else str(v)
    return "\n".join(f"{k}= {val(v)}" for k, v in c.items()) + "\n"


class Runner:
    def __init__(self, system, exe: Path, work: Path, log=print, timeout: float = 120.0):
        self.system, self.exe, self.work, self.log, self.timeout = system, exe, work, log, timeout
        self.n, self.m = system.n, len(system.params)
        self.dummy = self.m + 1
        self.count = 0
        self.fine = False

    def pidx(self, name: str) -> int:
        return list(self.system.params).index(name) + 1

    def run(self, consts: dict, start=None, restart: str | None = None) -> dict:
        """One AUTO run. start = (state, params) for a new branch; restart = a saved s-file to start from.
        Returns the parsed b-file and the names of the saved files."""
        self.count += 1
        tag = f"r{self.count}"
        w = self.work
        for f in ("fort.2", "fort.3", "fort.7", "fort.8", "fort.9"):
            (w / f).unlink(missing_ok=True)
        # NPAR = AUTO's default 36: fold-of-cycles continuation keeps internal parameters beyond PAR(11)
        base = dict(NDIM=self.n, NPAR=max(36, self.dummy + 1), IID=2, NPR=10000,
                    EPSL=1e-8, EPSU=1e-8, EPSS=1e-6, ITMX=8, NWTN=3, ITNW=7, JAC=0, NTST=40, NCOL=4, IAD=3, MXBF=0,
                    ILP=1, ISP=2, ISW=1, IRS=0, IPS=1)
        if self.fine:
            # recheck mode: 5x smaller steps, finer mesh, tighter tolerances
            base.update(EPSL=1e-10, EPSU=1e-10, NTST=100)
            consts = dict(consts)
            for k in ("DS", "DSMAX"):
                if k in consts:
                    consts[k] = consts[k] / 5
            if "NMX" in consts:
                consts["NMX"] = consts["NMX"] * 5
        (w / "fort.2").write_text(constants(**{**base, **consts}))
        if start is not None:
            u, par = start
            pars = list(par) + [0.0] * (self.dummy - len(par))
            (w / "start.txt").write_text(" ".join(repr(float(v)) for v in u) + "\n" + " ".join(repr(float(v)) for v in pars) + "\n")
        if restart:
            shutil.copy(w / restart, w / "fort.3")
        try:
            subprocess.run([str(self.exe)], cwd=w, capture_output=True, text=True, timeout=self.timeout,
                           env={**os.environ, "PATH": _env_path()},
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired:
            self.log(f"AUTO run {tag} took longer than {self.timeout:.0f} s and was stopped")
        out = {"b": parse_b(w / "fort.7"), "s": f"s.{tag}", "d": f"d.{tag}"}
        for src, dst in (("fort.8", out["s"]), ("fort.9", out["d"])):
            if (w / src).exists():
                shutil.move(w / src, w / dst)
        return out


# ---------------------------------------------------------------------- reading AUTO's output
def _type(ty: int, ips: int) -> str | None:
    if ips == 2:
        return PERIODIC.get(abs(ty) % 10 if ty > 0 else ty)
    if ty == -32 or ty in KINDS:
        return KINDS.get(ty)
    return KINDS.get(int(np.sign(ty)) * (abs(ty) % 10))


def parse_b(path: Path) -> list[dict]:
    """The b-file (fort.7): one dict per printed point, with the column names AUTO writes in its header."""
    if not path.exists():
        return []
    names, rows = None, []
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        if line.lstrip().startswith("0 ") or line.lstrip() == "0":
            if "PT" in line and "TY" in line:
                head = re.split(r"\s{2,}", line.strip())
                # "0", "PT  TY  LAB" may merge: rebuild from the right-hand names
                cols = [h for h in head if h not in ("0",)]
                cols = [c for c in cols if c not in ("PT", "TY", "LAB", "PT  TY  LAB", "TY  LAB")]
                names = [c for c in cols if not re.fullmatch(r"(PT|TY|LAB)(\s+(PT|TY|LAB))*", c)]
            continue
        f = line.split()
        if names is None or len(f) < 4 + len(names):
            continue
        try:
            br, pt, ty, lab = int(f[0]), int(f[1]), int(f[2]), int(f[3])
            vals = [float(v.replace("D", "E")) if re.search(r"[0-9]", v) else float("nan") for v in f[4:4 + len(names)]]
        except ValueError:
            continue
        rows.append({"br": br, "pt": pt, "ty": ty, "lab": lab, "stable": pt < 0, **dict(zip(names, vals))})
    return rows


def lyapunov(path: Path) -> float | None:
    """The first Lyapunov coefficient AUTO prints in the d-file while following a Hopf point."""
    if not path.exists():
        return None
    for line in path.read_text(errors="replace").splitlines():
        m = re.search(r"GH\s+Function:\s*([-+0-9.Ee]+)", line)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return None
    return None


def _state(row: dict, n: int, prefix: str = "U") -> list[float]:
    return [row.get(f"{prefix}({i + 1})", float("nan")) for i in range(n)]


# ---------------------------------------------------------------------- the analysis
def analyse(system, vary: list[str], ranges: dict, starts: dict, periodic: bool = True, log=print, fine: bool = False) -> dict:
    """AUTO-07p's bifurcation points, in the layout of ``crosscheck.parse``. ``fine``: smaller steps, finer mesh."""
    res = {"one_param": {}, "two_param": [], "curves": {}, "cycles": {}, "cycle_points": {}, "errors": []}
    work = Path(tempfile.mkdtemp(prefix="nld_auto_"))
    try:
        exe = build(system, work)
        R = Runner(system, exe, work, log)
        R.fine = fine
        n = system.n
        for i, p in enumerate(vary):
            lo, hi = map(float, ranges[p])
            w = (hi - lo) or 1.0
            ip = R.pidx(p)
            pcol = f"PAR({ip})"
            seen = []
            hopf_labels, fold_labels = [], []
            for j, (pv, u0) in enumerate(starts.get(p, [])):
                par = [float(system.params[k]) for k in system.params]
                par[ip - 1] = float(pv)
                for sign in (1, -1):
                    c = dict(ICP=[ip], DS=sign * 0.002 * w, DSMIN=1e-7 * w, DSMAX=0.02 * w, NMX=3000,
                             UZSTOP={ip: [lo, hi]}, NPR=10000)
                    out = R.run(c, start=(u0, par))
                    for row in out["b"]:
                        kind = _type(row["ty"], 1)
                        if not kind or row["lab"] == 0:
                            continue
                        x = _state(row, n)
                        val = row.get(pcol)
                        if val is None or not lo - 1e-9 <= val <= hi + 1e-9:
                            continue
                        if any(s["kind"] == kind and abs(s["p"] - val) < 1e-6 * w and np.allclose(s["x"], x, atol=1e-5) for s in seen):
                            continue
                        item = {"kind": kind, "p": val, "x": x}
                        seen.append(item)
                        if kind == "hopf":
                            hopf_labels.append((out["s"], row["lab"], item))
                        if kind == "fold":
                            fold_labels.append((out["s"], row["lab"], item))
            res["one_param"][p] = seen
            log(f"AUTO: {len(seen)} point(s) in {p}")
            # Hopf type: follow the Hopf point a few steps in the dummy parameter; AUTO prints l1 on the way
            for sfile, lab, item in hopf_labels:
                out = R.run(dict(IRS=lab, ISW=2, ICP=[ip, R.dummy], DS=0.001, DSMIN=1e-8, DSMAX=0.01, NMX=3), restart=sfile)
                l1 = lyapunov(work / out["d"])
                if l1 is not None:
                    item["l1"] = l1
                    item["type"] = "subcritical" if l1 > 0 else "supercritical" if l1 < 0 else None
            # periodic orbits from each Hopf point (planar systems, like the engine's return map)
            if periodic and n == 2:
                for sfile, lab, item in hopf_labels:
                    c = dict(IRS=lab, IPS=2, ICP=[ip, 11], DS=0.002 * w, DSMIN=1e-7 * w, DSMAX=0.02 * w, NMX=600,
                             UZSTOP={ip: [lo, hi], 11: 1000.0})
                    out = R.run(c, restart=sfile)
                    for row in out["b"]:
                        val = row.get(pcol)
                        if val is None or not lo <= val <= hi or row["pt"] == 0:
                            continue
                        mx = row.get("MAX U(1)")
                        mn = row.get("MIN U(1)")           # AUTO prints only the maximum by default
                        per = row.get("PAR(11)", row.get("PERIOD"))
                        res["cycles"].setdefault(p, []).append({"p": val, "max": mx, "min": mn, "period": per,
                                                                "stable": row["stable"]})
                        kind = _type(row["ty"], 2)
                        if kind and row["lab"]:
                            res["cycle_points"].setdefault(p, []).append({"kind": kind, "p": val, "sfile": out["s"], "lab": row["lab"]})
            # two-parameter curves from the first varied parameter, as the engine does
            if i == 0 and len(vary) >= 2:
                q = vary[1]
                qlo, qhi = map(float, ranges[q])
                iq = R.pidx(q)
                # Each curve is followed twice, with the two parameters in both orders: AUTO labels a turning
                # point of the curve in its first parameter ("LP" on the curve), and a codimension-2 point
                # that falls exactly on such a turn (e.g. BT at the tip of a fold parabola) would be hidden.
                for name, labels in (("fold", fold_labels), ("hopf", hopf_labels)):
                    for sfile, lab, _ in labels[:2]:
                        for order, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
                            icp = [ip, iq] if order == 0 else [iq, ip]
                            c = dict(IRS=lab, ISW=2, ICP=icp, DS=sign * 0.002 * (qhi - qlo), DSMIN=1e-8,
                                     DSMAX=0.02 * (qhi - qlo), NMX=3000, UZSTOP={ip: [lo, hi], iq: [qlo, qhi]})
                            out = R.run(c, restart=sfile)
                            curve = res["curves"].setdefault(name, {"p1": [], "p2": []})
                            for row in out["b"]:
                                a, b = row.get(pcol), row.get(f"PAR({iq})")
                                if a is None or b is None:
                                    continue
                                if order == 0:
                                    curve["p1"].append(a)
                                    curve["p2"].append(b)
                                kind = _type(row["ty"], 1)
                                if kind in ("bt", "cusp", "zh", "gh") and lo <= a <= hi and qlo <= b <= qhi:
                                    if not any(t["kind"] == kind and abs(t["p1"] - a) < 1e-4 * w and abs(t["p2"] - b) < 1e-4 * (qhi - qlo)
                                               for t in res["two_param"]):
                                        res["two_param"].append({"kind": kind, "p1": a, "p2": b, "on": name})
                # fold of cycles: follow the first one in (p, q) with the period free
                # (two stages, as in AUTO's demo plp: the first run only builds the starting data of the
                # extended system; the continuation proper restarts from its last point)
                for cp in [c for c in res["cycle_points"].get(p, []) if c["kind"] == "fold"][:1]:
                    curve = res["curves"].setdefault("lpc", {"p1": [], "p2": []})
                    c = dict(IPS=2, ISW=2, ICP=[ip, iq, 11], DSMIN=1e-8, DSMAX=0.02 * (qhi - qlo), NMX=800,
                             UZSTOP={ip: [lo, hi], iq: [qlo, qhi]})
                    first = R.run(dict(c, IRS=cp["lab"], DS=0.005 * (qhi - qlo)), restart=cp["sfile"])
                    labs = [row["lab"] for row in first["b"] if row["lab"]]
                    if not labs:
                        res["errors"].append(f"fold of cycles in ({p}, {q}): AUTO could not start the curve")
                        continue
                    for sign in (1, -1):
                        out = R.run(dict(c, IRS=labs[-1], DS=sign * 0.005 * (qhi - qlo)), restart=first["s"])
                        for row in out["b"]:
                            a, b = row.get(pcol), row.get(f"PAR({iq})")
                            if a is not None and b is not None:
                                curve["p1"].append(a)
                                curve["p2"].append(b)
        for cps in res["cycle_points"].values():
            for c in cps:
                c.pop("sfile", None)
                c.pop("lab", None)
        return res
    finally:
        shutil.rmtree(work, ignore_errors=True)


def version() -> str:
    f = AUTO_DIR / "CHANGELOG"
    if f.exists():
        m = re.search(r"(\d+\.\d+\.\d+)", f.read_text(errors="replace")[:4000])
        if m:
            return m.group(1)
    return "07p"


def run(system, vary, ranges, ours: dict, periodic: bool = True, log=print) -> dict:
    """Run AUTO-07p on the system and compare with NLD-Lab's saved analysis (figdata JSON)."""
    from .analysis import find_equilibria
    from .crosscheck import compare, start_points
    starts = start_points(system, vary, ranges, find_equilibria)
    if not any(starts.values()):
        raise AutoError("No equilibrium found in the ranges to start the continuation from.")
    log(f"Continuing {sum(len(v) for v in starts.values())} equilibrium branch(es) with AUTO-07p")
    auto = analyse(system, vary, ranges, starts, periodic, log)
    return {"auto": version(), "bk": auto, "comparison": compare(ours, auto, ranges, tool="AUTO-07p")}

"""Diagnose numpy/scipy/torch DLL problems on Windows.

Runs each check in its own process, so a crash is reported instead of stopping
this script, twice: with PATH as inherited, and with the environment's DLL
folders first (what `conda activate` does). Also lists every folder on PATH
that holds a BLAS/LAPACK/MKL DLL, which is where a wrong copy comes from.
Exit code 0 if every check passes with the environment's folders first.
"""
import glob
import os
import subprocess
import sys

CHECKS = {
    "numpy linalg alone": "import numpy as np; np.linalg.solve(np.eye(3), np.ones(3)); np.linalg.eigvals(np.eye(3)); np.linalg.lstsq(np.eye(3), np.ones(3), rcond=None)",
    "scipy linalg alone": "import numpy as np, scipy.linalg; scipy.linalg.expm(np.eye(2))",
    "numpy, then torch, then numpy linalg": "import numpy as np; import torch; np.linalg.solve(np.eye(3), np.ones(3))",
    "torch first, then numpy linalg": "import torch; import numpy as np; np.linalg.solve(np.eye(3), np.ones(3))",
    "nldlab (guards PATH itself)": "import nldlab, numpy as np; np.linalg.solve(np.eye(3), np.ones(3))",
    "torch GPU after numpy linalg": "import numpy as np; np.linalg.solve(np.eye(3), np.ones(3)); import torch; x = torch.randn(64, 64, device='cuda'); float((x @ x).sum())",
}
PATTERNS = ("liblapack", "libblas", "libcblas", "mkl_rt", "openblas", "libiomp5")


def env_dirs():
    p = sys.prefix
    dirs = [os.path.join(p, "Library", "mingw-w64", "bin"), os.path.join(p, "Library", "usr", "bin"),
            os.path.join(p, "Library", "bin"), os.path.join(p, "Scripts"), p]
    return [d for d in dirs if os.path.isdir(d)]


def run_checks(env, label):
    print(f"\n--- {label} ---")
    failed = 0
    for name, code in CHECKS.items():
        if "cuda" in code and os.name != "nt":
            continue
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=env)
        ok = r.returncode == 0
        failed += not ok
        code_str = f"{r.returncode & 0xFFFFFFFF:#x}" if r.returncode else "0"
        detail = "" if ok else f"  (exit code {code_str}) {r.stderr.strip()[-200:]}"
        print(f"[{'ok' if ok else 'FAIL'}] {name}{detail}")
    return failed


def main():
    print(f"python {sys.version.split()[0]} at {sys.executable}")
    for mod in ("numpy", "scipy", "torch"):
        r = subprocess.run([sys.executable, "-c", f"import {mod}; print({mod}.__version__)"], capture_output=True, text=True)
        print(f"{mod:<6} {r.stdout.strip() or 'not importable'}")

    print("\nFolders on PATH (in search order) holding BLAS/LAPACK/MKL/OpenMP DLLs:")
    seen = 0
    for i, d in enumerate(os.environ.get("PATH", "").split(os.pathsep)):
        if not d or not os.path.isdir(d):
            continue
        hits = sorted({os.path.basename(f) for f in glob.glob(os.path.join(d, "*.dll"))
                       if os.path.basename(f).lower().startswith(PATTERNS)})
        if hits:
            seen += 1
            mine = " <- this environment" if os.path.normcase(d).startswith(os.path.normcase(sys.prefix)) else ""
            print(f"  {i:>3}. {d}{mine}\n       {', '.join(hits[:8])}{' ...' if len(hits) > 8 else ''}")
    if not seen:
        print("  (none)")

    inherited = run_checks(dict(os.environ), "PATH as inherited")
    fixed_env = dict(os.environ)
    fixed_env["PATH"] = os.pathsep.join(env_dirs() + [fixed_env.get("PATH", "")])
    fixed = run_checks(fixed_env, "PATH with this environment's folders first (as conda activate does)")
    print(f"\n{inherited} failure(s) with inherited PATH, {fixed} with the environment first")
    sys.exit(1 if fixed else 0)


if __name__ == "__main__":
    main()

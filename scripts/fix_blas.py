"""Switch numpy and scipy in this environment to the PyPI builds (OpenBLAS, no OpenMP).

Why: conda-forge's numpy/scipy on Windows can use Intel MKL, which loads an
OpenMP runtime. PyTorch ships another OpenMP runtime. Loaded together they
abort ("OMP: Error #15") or fail to load torch's DLLs ("WinError 127"). The
PyPI wheels bundle OpenBLAS without OpenMP, so they coexist with torch.
Keeps the same versions. Safe to run more than once.
"""
import subprocess
import sys

PROBE = ("import json, numpy, scipy; cfg = numpy.show_config(mode='dicts'); "
         "print(json.dumps({'numpy': numpy.__version__, 'scipy': scipy.__version__, "
         "'blas': cfg['Build Dependencies']['blas']['name']}))")


def probe():
    r = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[-500:])
        return None
    import json
    return json.loads(r.stdout.strip().splitlines()[-1])


def pip(*args):
    cmd = [sys.executable, "-m", "pip", "install", *args]
    print(">", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:], sep="\n", flush=True)
    return r.returncode == 0


def main():
    before = probe()
    print(f"before: {before}")
    if before and "openblas" in before["blas"].lower():
        print("numpy already uses OpenBLAS; nothing to do.")
        return 0
    nv, sv = (before["numpy"], before["scipy"]) if before else (None, None)
    pins = [f"numpy=={nv}", f"scipy=={sv}"] if nv else ["numpy", "scipy"]
    ok = (pip("--force-reinstall", "--no-deps", *pins)
          or pip("--ignore-installed", "--no-deps", *pins)
          or pip("--force-reinstall", "--no-deps", "numpy", "scipy"))
    after = probe()
    print(f"after: {after}")
    good = bool(ok and after and "openblas" in after["blas"].lower())
    print("numpy/scipy now use the PyPI OpenBLAS builds." if good else "Switch did not complete; see messages above.")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())

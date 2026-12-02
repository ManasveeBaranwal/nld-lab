"""Windows: make sure the conda environment's own DLLs are found first.

Conda's numpy loads its BLAS/LAPACK library (liblapack.dll, MKL) the first time
linear algebra is used, searching PATH. When Python is started without
``conda activate`` (for example from a .bat file or an IDE), PATH may hold
another program's copy (MATLAB, Intel oneAPI, another Python), and numpy then
crashes with "Windows fatal exception: code 0xc06d007f". Putting the
environment's Library\\bin first on PATH, as activation does, prevents that.
"""
import os
import sys


def ensure_env_dll_path() -> bool:
    """Prepend the environment's DLL folders to PATH. Returns True if PATH changed."""
    if os.name != "nt":
        return False
    prefix = sys.prefix
    wanted = [os.path.join(prefix, *p) for p in (("Library", "mingw-w64", "bin"), ("Library", "usr", "bin"),
                                                ("Library", "bin"), ("Scripts",), ())]
    wanted = [d for d in wanted if os.path.isdir(os.path.join(d))]
    current = os.environ.get("PATH", "").split(os.pathsep)
    norm = [os.path.normcase(os.path.normpath(p)) for p in current if p]
    head = [os.path.normcase(os.path.normpath(d)) for d in wanted]
    if norm[: len(head)] == head:
        return False
    rest = [p for p, n in zip([p for p in current if p], norm) if n not in head]
    os.environ["PATH"] = os.pathsep.join(wanted + rest)
    return True

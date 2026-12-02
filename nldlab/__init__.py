"""NLD-Lab: test whether neural networks learn the bifurcation structure of nonlinear systems."""
from ._windows import ensure_env_dll_path

ensure_env_dll_path()  # Windows: conda env DLLs first, before numpy loads LAPACK (no-op elsewhere)

from .systems import ODESystem, SystemParseError, get_system, list_systems  # noqa: E402

__version__ = "0.1.0.dev0"
__all__ = ["ODESystem", "SystemParseError", "get_system", "list_systems", "__version__"]

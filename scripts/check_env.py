"""Print the versions NLD-Lab depends on and whether PyTorch can see the GPU.

Run from the repo root:  python scripts/check_env.py
"""
import importlib
import platform
import sys


def version_of(name):
    try:
        mod = importlib.import_module(name)
        return getattr(mod, "__version__", "installed")
    except ImportError:
        return "NOT INSTALLED"


def main():
    print(f"Python     {sys.version.split()[0]}  ({platform.system()} {platform.machine()})")
    for name in ["numpy", "scipy", "sympy", "matplotlib", "pytest", "nldlab"]:
        print(f"{name:<10} {version_of(name)}")

    print()
    try:
        import torch
    except ImportError:
        print("torch      NOT INSTALLED (needed from Phase 2; see README)")
        return

    print(f"torch      {torch.__version__}")
    if torch.cuda.is_available():
        dev = torch.cuda.get_device_properties(0)
        print(f"CUDA       available, device 0 = {dev.name}, {dev.total_memory / 1024**3:.1f} GB")
        x = torch.randn(1024, 1024, device="cuda")
        print(f"GPU check  matmul ok, result norm {float((x @ x).norm()):.1f}")
    else:
        print("CUDA       NOT available. Reinstall torch with the CUDA command from pytorch.org.")


if __name__ == "__main__":
    main()

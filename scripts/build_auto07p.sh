#!/bin/sh
# Compiles the AUTO-07p continuation library into tools/auto-07p/lib/*.o, which nldlab/auto07p.py links into a
# small program per system. Needs gfortran and the AUTO-07p sources in tools/auto-07p:
#   git clone --depth 1 https://github.com/auto-07p/auto-07p.git tools/auto-07p
#   sh scripts/build_auto07p.sh
# On Windows, scripts\install_auto07p.bat does both, with gfortran from the conda env "nldlab-auto" (run from Git
# Bash); on Linux/macOS gfortran from the system or conda (e.g. `conda install -c conda-forge gfortran`) is used.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV="${NLDLAB_AUTO_ENV:-}"
if [ -z "$ENV" ] && command -v cygpath >/dev/null 2>&1; then
  ENV="$(cygpath -u "$USERPROFILE")/miniforge3/envs/nldlab-auto"
fi
if [ -n "$ENV" ]; then
  export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Library/usr/bin:$ENV/bin:$ENV:$PATH"
fi
command -v gfortran >/dev/null 2>&1 || { echo "gfortran not found: install it first"; exit 1; }
cd "$ROOT/tools/auto-07p/src"
mkdir -p ../lib
FC="gfortran -O2 -fallow-argument-mismatch -J ../lib -I ../lib -I ../include"
# in dependency order (from src/Makefile.in); nompi.f90 replaces mpi.f90 (single process)
for pair in auto_constants:auto_constants nompi:mpi mesh:mesh support:support f2003:compat io:io interfaces:interfaces \
            ae:ae solvebv:solvebv bvp:bvp toolboxae:toolboxae toolboxbv:toolboxbv floquet:floquet \
            equilibrium:equilibrium maps:maps timeint:timeint periodic:periodic optimization:optimization \
            parabolic:parabolic homcont:homcont main:main; do
  src="${pair%%:*}.f90"; obj="${pair##*:}.o"
  echo "  $src"
  $FC -c "$src" -o "../lib/$obj"
done
for f in blas lapack; do echo "  $f.f"; $FC -std=legacy -c "$f.f" -o "../lib/$f.o"; done
echo "AUTO-07p library built in tools/auto-07p/lib"

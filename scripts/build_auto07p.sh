#!/bin/sh
# Compiles the AUTO-07p continuation library on Windows with gfortran from the conda env "nldlab-auto"
# (AUTO's own configure script needs Linux or macOS). Run from Git Bash:  sh scripts/build_auto07p.sh
# Result: tools/auto-07p/lib/*.o, linked by nldlab/auto07p.py into a small program per system.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV="${NLDLAB_AUTO_ENV:-$(cygpath -u "$USERPROFILE")/miniforge3/envs/nldlab-auto}"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Library/usr/bin:$ENV:$PATH"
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

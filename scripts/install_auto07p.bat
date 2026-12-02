@echo off
rem One-time setup for the AUTO-07p cross-check on the Analyse page.
rem Creates a small conda env "nldlab-auto" with the gfortran compiler, downloads AUTO-07p from GitHub
rem into tools\auto-07p and compiles its library (about 300 MB, 5-10 minutes).
setlocal
cd /d "%~dp0.."
set "CONDA=%USERPROFILE%\miniforge3\Scripts\conda.exe"
set "AENV=%USERPROFILE%\miniforge3\envs\nldlab-auto"
if not exist runs mkdir runs
if not exist "%AENV%\Library\bin\gfortran.exe" if not exist "%AENV%\Library\mingw-w64\bin\gfortran.exe" (
  echo Creating the compiler environment nldlab-auto...
  "%CONDA%" create -y -n nldlab-auto -c conda-forge gfortran make git
)
if not exist tools mkdir tools
if not exist tools\auto-07p\src\main.f90 (
  echo Downloading AUTO-07p...
  "%AENV%\Library\bin\git.exe" clone --depth 1 https://github.com/auto-07p/auto-07p.git tools\auto-07p || git clone --depth 1 https://github.com/auto-07p/auto-07p.git tools\auto-07p
)
echo Compiling the AUTO-07p library...
set "SH=%AENV%\Library\usr\bin\sh.exe"
if not exist "%SH%" set "SH=%ProgramFiles%\Git\bin\sh.exe"
"%SH%" scripts/build_auto07p.sh > runs\install_auto07p.log 2>&1
type runs\install_auto07p.log
set "ENVPY=%USERPROFILE%\miniforge3\envs\nldlab\python.exe"
"%ENVPY%" -c "from nldlab import auto07p as A; print('AUTO-07p', A.version(), 'is ready.' if A.installed() else 'is NOT ready - see the log above.')"
echo.
echo Done. If you see an error above, send a screenshot of this window (the log is in runs\install_auto07p.log).
pause

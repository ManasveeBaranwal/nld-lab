@echo off
rem One-time setup for the BifurcationKit cross-check on the Analyse page.
rem Installs juliacall, then lets it download Julia and BifurcationKit.jl (about 1 GB, 10-20 minutes).
setlocal
cd /d "%~dp0.."
set "ENV=%USERPROFILE%\miniforge3\envs\nldlab"
set "ENVPY=%ENV%\python.exe"
set "PATH=%ENV%\Library\mingw-w64\bin;%ENV%\Library\usr\bin;%ENV%\Library\bin;%ENV%\Scripts;%ENV%;%PATH%"
if not exist runs mkdir runs
echo Installing juliacall, PySINDy and torchdiffeq...
"%ENVPY%" -m pip install juliacall pysindy torchdiffeq
echo.
echo Downloading Julia and BifurcationKit. This takes 10-20 minutes the first time; please wait.
"%ENVPY%" -c "from nldlab import crosscheck as C; jl = C.ensure_julia(); print('BifurcationKit', jl.seval('string(pkgversion(BifurcationKit))'), 'is ready.')" > runs\install_bifurcationkit.log 2>&1
type runs\install_bifurcationkit.log
echo.
echo Done. If you see an error above, send a screenshot of this window (the full log is in runs\install_bifurcationkit.log).
pause

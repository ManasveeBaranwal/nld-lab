@echo off
rem Analyses the models from the quick training run and scores them against the true system.
rem A few minutes. Output is saved to runs\analyse_quick.log.
setlocal
cd /d "%~dp0.."
rem Use the nldlab environment with its DLL folders first on PATH, as "conda activate nldlab" does.
set "ENV=%USERPROFILE%\miniforge3\envs\nldlab"
set "ENVPY=%ENV%\python.exe"
set "PATH=%ENV%\Library\mingw-w64\bin;%ENV%\Library\usr\bin;%ENV%\Library\bin;%ENV%\Scripts;%ENV%;%PATH%"
if not exist runs mkdir runs
set "LOG=runs\analyse_quick.log"
echo Analysing the quick-run models...
"%ENVPY%" -u examples\03_analyse_trained.py --tag paper1-vdp_bautin-quick --quick --prob > "%LOG%" 2>&1
echo.
echo Done. Full log: %CD%\%LOG%
echo Scorecard and figure: %CD%\runs\paper1-vdp_bautin-quick-analysis
pause

@echo off
rem Switches numpy/scipy to the PyPI builds if needed (avoids an OpenMP clash with torch),
rem then diagnoses, runs all tests and a short GPU training run of every model.
rem Output is saved to runs\fix_and_check.log.
setlocal
cd /d "%~dp0.."
rem Use the nldlab environment with its DLL folders first on PATH, as "conda activate nldlab" does.
set "ENV=%USERPROFILE%\miniforge3\envs\nldlab"
set "ENVPY=%ENV%\python.exe"
set "PATH=%ENV%\Library\mingw-w64\bin;%ENV%\Library\usr\bin;%ENV%\Library\bin;%ENV%\Scripts;%ENV%;%PATH%"
if not exist runs mkdir runs
set "LOG=runs\fix_and_check.log"
echo NLD-Lab check > "%LOG%"
echo Started %date% %time% >> "%LOG%"

echo [1/4] Making numpy and scipy compatible with torch...
echo. >> "%LOG%"
echo === fix_blas === >> "%LOG%"
"%ENVPY%" scripts\fix_blas.py >> "%LOG%" 2>&1

echo [2/4] Checking numpy, scipy and torch together...
echo. >> "%LOG%"
echo === diagnose === >> "%LOG%"
"%ENVPY%" scripts\diagnose_dll.py >> "%LOG%" 2>&1

echo [3/4] Running the test suite, about a minute...
echo. >> "%LOG%"
echo === pytest === >> "%LOG%"
"%ENVPY%" -m pytest -q >> "%LOG%" 2>&1

echo [4/4] Quick training of all six models on the GPU, a few minutes...
echo. >> "%LOG%"
echo === examples\02_train_paper1.py --quick === >> "%LOG%"
"%ENVPY%" -u examples\02_train_paper1.py --quick >> "%LOG%" 2>&1

echo. >> "%LOG%"
echo Finished %date% %time% >> "%LOG%"
echo.
echo Done. Full log: %CD%\%LOG%
pause

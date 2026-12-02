@echo off
rem Phase 2 check: runs all tests, then a short training run of every model on the GPU.
rem Output is saved to runs\phase2_check.log.
setlocal
cd /d "%~dp0.."
rem Use the nldlab environment with its DLL folders first on PATH, as "conda activate nldlab" does.
set "ENV=%USERPROFILE%\miniforge3\envs\nldlab"
set "ENVPY=%ENV%\python.exe"
set "PATH=%ENV%\Library\mingw-w64\bin;%ENV%\Library\usr\bin;%ENV%\Library\bin;%ENV%\Scripts;%ENV%;%PATH%"
if not exist runs mkdir runs
set "LOG=runs\phase2_check.log"
echo NLD-Lab Phase 2 check > "%LOG%"
echo Started %date% %time% >> "%LOG%"
echo [1/2] Running the test suite, about a minute...
echo. >> "%LOG%"
echo === pytest === >> "%LOG%"
"%ENVPY%" -m pytest -q >> "%LOG%" 2>&1
echo [2/2] Quick training of all six models on the GPU, a few minutes...
echo. >> "%LOG%"
echo === examples\02_train_paper1.py --quick === >> "%LOG%"
"%ENVPY%" -u examples\02_train_paper1.py --quick >> "%LOG%" 2>&1
echo. >> "%LOG%"
echo Finished %date% %time% >> "%LOG%"
echo.
echo Done. Full log: %CD%\%LOG%
pause

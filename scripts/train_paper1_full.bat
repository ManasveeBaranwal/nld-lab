@echo off
rem Full Paper 1 experiment on the GPU: trains all six models (10^5 chunks, 300 epochs),
rem then analyses each trained model and scores it against the true system.
rem Takes about 2 hours on an RTX 4060. Output is saved to runs\train_paper1_full.log.
setlocal
cd /d "%~dp0.."
rem Use the nldlab environment with its DLL folders first on PATH, as "conda activate nldlab" does.
set "ENV=%USERPROFILE%\miniforge3\envs\nldlab"
set "ENVPY=%ENV%\python.exe"
set "PATH=%ENV%\Library\mingw-w64\bin;%ENV%\Library\usr\bin;%ENV%\Library\bin;%ENV%\Scripts;%ENV%;%PATH%"
if not exist runs mkdir runs
set "LOG=runs\train_paper1_full.log"
echo Training all models on model 4 of Kuptsov et al., then analysing them. About 2 hours.
echo Progress is written to %CD%\%LOG%
echo === training === > "%LOG%"
"%ENVPY%" -u examples\02_train_paper1.py --system vdp_bautin --epochs 300 >> "%LOG%" 2>&1
echo Training finished. Analysing the trained models...
echo. >> "%LOG%"
echo === analysis === >> "%LOG%"
"%ENVPY%" -u examples\03_analyse_trained.py --tag paper1-vdp_bautin --prob >> "%LOG%" 2>&1
echo.
echo Done. Full log: %CD%\%LOG%
echo Scorecard and figure: %CD%\runs\paper1-vdp_bautin-analysis
pause

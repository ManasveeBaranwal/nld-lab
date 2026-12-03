@echo off
rem Reproduces Kuptsov, Panyushev & Stankevich (Chaos 2026) with NLD-Lab's Euler map and writes a report.
rem   run_repro_kuptsov.bat            their settings: 1000 epochs, samples 1 and 2, seeds 0,1,2 (overnight)
rem   run_repro_kuptsov.bat quick      200 epochs (a few hours)
rem Close NLD-Lab first, or at least do not train anything else at the same time.
setlocal
cd /d "%~dp0.."
set "ENV=%USERPROFILE%\miniforge3\envs\nldlab"
set "ENVPY=%ENV%\python.exe"
set "PATH=%ENV%\Library\mingw-w64\bin;%ENV%\Library\usr\bin;%ENV%\Library\bin;%ENV%\Scripts;%ENV%;%PATH%"
set "EXTRA="
if /i "%~1"=="quick" set "EXTRA=--quick"
"%ENVPY%" -m nldlab.repro_kuptsov %EXTRA%
echo.
echo Finished. The report is in runs\repro_kuptsov\ (open report.md). If you see an error above, send a screenshot.
pause

@echo off
rem Runs the publishing checklist on one saved system and writes a report.
rem   run_experiments.bat bt_test            full settings (overnight on the GPU)
rem   run_experiments.bat bt_test quick      smaller data and fewer epochs (about an hour)
rem Close NLD-Lab first, or at least do not train anything else at the same time (it shares the GPU).
setlocal
cd /d "%~dp0.."
set "ENV=%USERPROFILE%\miniforge3\envs\nldlab"
set "ENVPY=%ENV%\python.exe"
set "PATH=%ENV%\Library\mingw-w64\bin;%ENV%\Library\usr\bin;%ENV%\Library\bin;%ENV%\Scripts;%ENV%;%PATH%"
if "%~1"=="" (
  echo Usage: run_experiments.bat SYSTEM_NAME [quick]
  echo Example: run_experiments.bat bt_test
  pause
  exit /b 1
)
set "EXTRA="
if /i "%~2"=="quick" set "EXTRA=--quick"
"%ENVPY%" -m nldlab.experiments --system "%~1" %EXTRA%
echo.
echo Finished. The report is in runs\experiments\ (open report.md). If you see an error above, send a screenshot.
pause

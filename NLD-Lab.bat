@echo off
rem ============================================================================================
rem  NLD-Lab: double-click to open. Close this window to close NLD-Lab.
rem   1. makes sure Ollama (the local assistant model) is running - it stays in the tray after
rem      you close NLD-Lab, so you never have to start it yourself;
rem   2. stops an NLD-Lab that is already running (so you always get the newest version);
rem   3. starts NLD-Lab and opens it in your browser at http://127.0.0.1:8600
rem ============================================================================================
setlocal
title NLD-Lab
cd /d "%~dp0"
set "ENV=%USERPROFILE%\miniforge3\envs\nldlab"
set "ENVPY=%ENV%\python.exe"
set "PATH=%ENV%\Library\mingw-w64\bin;%ENV%\Library\usr\bin;%ENV%\Library\bin;%ENV%\Scripts;%ENV%;%PATH%"
set "PORT=8600"
if not exist runs mkdir runs
if not exist "%ENVPY%" (
  echo Could not find Python at %ENVPY%
  echo The nldlab environment is missing. Run scripts\fix_and_check.bat first.
  pause
  exit /b 1
)

echo [1/3] Assistant model (Ollama)...
powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing http://127.0.0.1:11434/api/version -TimeoutSec 3 | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
  if exist "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe" (
    start "" "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe"
    powershell -NoProfile -Command "for ($i = 0; $i -lt 30; $i++) { try { Invoke-WebRequest -UseBasicParsing http://127.0.0.1:11434/api/version -TimeoutSec 2 | Out-Null; exit 0 } catch { Start-Sleep -Seconds 1 } }; exit 1"
    if errorlevel 1 (echo       Ollama did not answer yet; the assistant will work once it has started.) else (echo       Ollama started.)
  ) else (
    echo       Ollama is not installed - NLD-Lab works, only the assistant needs it.
  )
) else (
  echo       Ollama is already running.
)

echo [2/3] Closing an NLD-Lab that is already open, if any...
powershell -NoProfile -Command "Get-NetTCPConnection -State Listen -LocalPort %PORT% -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue; '      stopped the old one' }"

"%ENVPY%" -c "import fastapi, uvicorn, multipart, pandas, pysindy, torchdiffeq" 2>nul
if errorlevel 1 (
  echo Installing the web server and model packages, one time only, a few minutes...
  "%ENVPY%" -m pip install fastapi "uvicorn[standard]" python-multipart pandas pysindy torchdiffeq
)

echo [3/3] Starting NLD-Lab. Your browser opens at http://127.0.0.1:%PORT%
echo.
echo       Keep this window open while you work.  Close it (or press Ctrl+C) to close NLD-Lab.
echo.
set "NLDLAB_PORT=%PORT%"
"%ENVPY%" -m web.server
echo.
echo NLD-Lab stopped. If you see an error above, send a screenshot of this window.
pause

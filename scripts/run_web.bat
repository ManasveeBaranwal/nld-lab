@echo off
rem Starts NLD-Lab (the new web app) and opens it in your browser at http://127.0.0.1:8600
rem Keep this window open while you use it; close it to stop. Works offline.
rem The older Streamlit interface is still available: run_app_old_streamlit.bat
setlocal
cd /d "%~dp0.."
set "ENV=%USERPROFILE%\miniforge3\envs\nldlab"
set "ENVPY=%ENV%\python.exe"
set "PATH=%ENV%\Library\mingw-w64\bin;%ENV%\Library\usr\bin;%ENV%\Library\bin;%ENV%\Scripts;%ENV%;%PATH%"
if not exist runs mkdir runs
if not exist "%ENVPY%" (
  echo Could not find Python at %ENVPY%
  echo The nldlab environment is missing. Run scripts\fix_and_check.bat first.
  pause
  exit /b 1
)
"%ENVPY%" -c "import fastapi, uvicorn, multipart, pandas, pysindy, torchdiffeq" 2>nul
if errorlevel 1 (
  echo Installing the web server and model packages, one time only, a few minutes...
  "%ENVPY%" -m pip install fastapi "uvicorn[standard]" python-multipart pandas pysindy torchdiffeq
)
echo.
echo Starting NLD-Lab. Your browser will open at http://127.0.0.1:8600
echo Keep this window open. Close it to stop.
echo.
"%ENVPY%" -m web.server
echo.
echo NLD-Lab stopped. If you see an error above, send a screenshot of this window.
pause

@echo off
rem Starts the NLD Lab interface in your web browser (http://localhost:8501).
rem Keep this window open while you use it; close it to stop the interface.
setlocal
cd /d "%~dp0.."
rem Use the nldlab environment with its DLL folders first on PATH, as "conda activate nldlab" does.
set "ENV=%USERPROFILE%\miniforge3\envs\nldlab"
set "ENVPY=%ENV%\python.exe"
set "PATH=%ENV%\Library\mingw-w64\bin;%ENV%\Library\usr\bin;%ENV%\Library\bin;%ENV%\Scripts;%ENV%;%PATH%"
if not exist runs mkdir runs
"%ENVPY%" -c "import streamlit" 2>nul || echo Installing Streamlit (one time, about a minute)...
"%ENVPY%" -c "import streamlit" 2>nul || "%ENVPY%" -m pip install "streamlit>=1.50"
rem Skip Streamlit's first-run e-mail question.
if not exist "%USERPROFILE%\.streamlit\credentials.toml" call :creds
echo.
echo Starting NLD Lab. Your browser will open at http://localhost:8501
echo Keep this window open. Close it to stop.
echo.
"%ENVPY%" -m streamlit run app\Home.py --browser.gatherUsageStats false
pause
goto :eof

:creds
if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
> "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
>> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
exit /b

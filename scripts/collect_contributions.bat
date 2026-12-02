@echo off
rem Files the contribution zips saved in contributions_inbox\ and builds the tables in contributions_db\.
setlocal
cd /d "%~dp0.."
set "ENV=%USERPROFILE%\miniforge3\envs\nldlab"
set "ENVPY=%ENV%\python.exe"
set "PATH=%ENV%\Library\mingw-w64\bin;%ENV%\Library\usr\bin;%ENV%\Library\bin;%ENV%\Scripts;%ENV%;%PATH%"
if not exist contributions_inbox mkdir contributions_inbox
"%ENVPY%" scripts\collect_contributions.py
echo.
echo Open contributions_db\summary.md for the overview.
pause

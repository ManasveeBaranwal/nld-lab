@echo off
rem Installs PyTorch with CUDA 13.0 into the nldlab conda environment and checks the GPU.
rem Output is saved to runs\install_torch.log.
setlocal
cd /d "%~dp0.."
rem Use the nldlab environment with its DLL folders first on PATH, as "conda activate nldlab" does.
set "ENV=%USERPROFILE%\miniforge3\envs\nldlab"
set "ENVPY=%ENV%\python.exe"
set "PATH=%ENV%\Library\mingw-w64\bin;%ENV%\Library\usr\bin;%ENV%\Library\bin;%ENV%\Scripts;%ENV%;%PATH%"
if not exist runs mkdir runs
set "LOG=runs\install_torch.log"
echo NLD-Lab: PyTorch install log > "%LOG%"
echo Started %date% %time% >> "%LOG%"
if not exist "%ENVPY%" echo ERROR: %ENVPY% not found. Create the environment first: conda env create -f environment.yml
if not exist "%ENVPY%" pause
if not exist "%ENVPY%" exit /b 1
echo [1/3] Checking the NVIDIA driver...
echo === nvidia-smi === >> "%LOG%"
nvidia-smi >> "%LOG%" 2>&1
echo [2/3] Installing torch with CUDA 13.0 into nldlab, about 2 GB...
echo === pip install torch === >> "%LOG%"
"%ENVPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu130 >> "%LOG%" 2>&1
echo [3/3] Checking the environment and GPU...
echo === check_env.py === >> "%LOG%"
"%ENVPY%" scripts\check_env.py >> "%LOG%" 2>&1
echo Finished %date% %time% >> "%LOG%"
type "%LOG%"
pause

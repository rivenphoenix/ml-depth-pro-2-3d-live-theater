@echo off
setlocal
cd /d "%~dp0"

set "ENV_NAME=%SBS_CONDA_ENV%"
if "%ENV_NAME%"=="" set "ENV_NAME=sbs-depthpro2"

set "PYTHON_BIN="
for %%D in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\Miniconda3" "%LOCALAPPDATA%\miniconda3" "%USERPROFILE%\anaconda3" "%ProgramData%\miniconda3") do (
    if exist "%%~D\envs\%ENV_NAME%\python.exe" (
        set "PYTHON_BIN=%%~D\envs\%ENV_NAME%\python.exe"
        set "ENV_DIR=%%~D\envs\%ENV_NAME%"
        goto :found
    )
)

echo Error: Conda environment '%ENV_NAME%' was not found.
echo Follow the Windows Miniconda install steps in README.md to create it.
pause
exit /b 1

:found
set "PATH=%ENV_DIR%;%ENV_DIR%\Library\bin;%ENV_DIR%\Scripts;%PATH%"
set "PYTHONUNBUFFERED=1"

if /I "%~1"=="--gradio" (
    "%PYTHON_BIN%" "%~dp0app.py" %2 %3 %4 %5 %6 %7 %8 %9
) else (
    "%PYTHON_BIN%" "%~dp0run.py" %*
)

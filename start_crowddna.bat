@echo off
title CrowdDNA Local Launch
echo =======================================================================
echo  Starting CrowdDNA - Real-World Crowd Intelligence Application
echo =======================================================================
echo.

set "PYTHON_EXE=python"
if exist "..\CrowdDNA\.venv-gpu\Scripts\python.exe" (
    set "PYTHON_EXE=..\CrowdDNA\.venv-gpu\Scripts\python.exe"
    echo [*] Detected GPU-accelerated environment with sm_120 support (.venv-gpu).
) else if exist ".venv-gpu\Scripts\python.exe" (
    set "PYTHON_EXE=.venv-gpu\Scripts\python.exe"
    echo [*] Detected GPU-accelerated environment with sm_120 support (.venv-gpu).
) else (
    where python >nul 2>nul
    if %errorlevel% neq 0 (
        echo [ERROR] Python not found in system PATH.
        echo Please install Python 3.10 or 3.11 from python.org.
        pause
        exit /b 1
    )
)

"%PYTHON_EXE%" run_app.py %*
if %errorlevel% neq 0 (
    echo.
    echo [NOTICE] CrowdDNA stopped with exit code %errorlevel%.
    pause
)

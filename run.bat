@echo off
setlocal EnableDelayedExpansion
title DeepGuard AI - Forensic Deepfake Detection Platform

:: Set working directory to project root
cd /d "%~dp0"

echo ===============================================================================
echo          DEEPGUARD AI -- FORENSIC DEEPFAKE DETECTION PLATFORM
echo ===============================================================================
echo.

:: -----------------------------------------------------------------------------
:: Step 1: Detect Python
:: -----------------------------------------------------------------------------
set "PYTHON_EXE="

if exist "venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"
    goto :PYTHON_READY
)

if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
    goto :PYTHON_READY
)

where python >nul 2>nul
if %errorlevel% equ 0 (
    set "PYTHON_EXE=python"
    goto :CREATE_VENV
)

where py >nul 2>nul
if %errorlevel% equ 0 (
    set "PYTHON_EXE=py -3"
    goto :CREATE_VENV
)

echo [ERROR] Python is not installed or not in your system PATH.
echo.
echo Please install Python (3.10 or higher):
echo 1. Download: https://www.python.org/downloads/
echo 2. Important: Check the box "Add Python to PATH" during installation.
echo.
pause
exit /b 1

:CREATE_VENV
echo [INFO] Setting up virtual environment for first-time use...
%PYTHON_EXE% -m venv venv
if %errorlevel% neq 0 (
    echo [WARNING] Could not create virtual environment. Running with system Python.
    goto :CHECK_DEPS
)
set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"

:PYTHON_READY
if exist "%~dp0venv\Scripts\activate.bat" (
    call "%~dp0venv\Scripts\activate.bat"
) else if exist "%~dp0.venv\Scripts\activate.bat" (
    call "%~dp0.venv\Scripts\activate.bat"
)

:CHECK_DEPS
echo [INFO] Checking dependencies...
"%PYTHON_EXE%" -c "import fastapi, uvicorn, PIL, cv2, torch, torchvision" >nul 2>nul
if %errorlevel% neq 0 (
    echo [INFO] Installing required dependencies from requirements.txt...
    echo [INFO] This only happens once and may take a couple of minutes. Please wait...
    echo.
    "%PYTHON_EXE%" -m pip install --upgrade pip
    "%PYTHON_EXE%" -m pip install -r "%~dp0requirements.txt"
    if %errorlevel% neq 0 (
        echo.
        echo [ERROR] Failed to install dependencies.
        echo Please ensure you have an active internet connection and try again.
        echo.
        pause
        exit /b 1
    )
    echo [OK] Dependencies successfully installed.
)

:: -----------------------------------------------------------------------------
:: Step 2: Launch Platform
:: -----------------------------------------------------------------------------
echo.
echo ===============================================================================
echo  DEEPGUARD AI -- SERVER STARTING
echo ===============================================================================
echo  Local URL:       http://localhost:8000
echo  Local API Docs:  http://localhost:8000/docs
echo.
echo  Network URL:     http://10.166.205.203:8000
echo  Network API Docs:http://10.166.205.203:8000/docs
echo.
echo  Keep this window open while using the application.
echo  Press Ctrl+C to stop the server.
echo ===============================================================================

:: Automatically open browser on this computer
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://localhost:8000"

:: Start FastAPI and allow network connections
"%PYTHON_EXE%" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Server stopped unexpectedly.
    pause
)

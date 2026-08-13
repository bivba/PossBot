@echo off
setlocal
chcp 65001 >nul 2>&1
title Twitch Music Bot - Setup

cd /d "%~dp0"

echo.
echo   Twitch Bot - setup
echo.

REM 1. Find uv or install it with the official installer.
echo   [1/3] Checking uv...
set "UV_CMD=uv"
where uv >nul 2>&1
if not errorlevel 1 goto uv_found

set "UV_INSTALL_DIR=%USERPROFILE%\.local\bin"
if exist "%UV_INSTALL_DIR%\uv.exe" (
    set "UV_CMD=%UV_INSTALL_DIR%\uv.exe"
    goto uv_found
)

echo          uv was not found. Installing uv...
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "$env:UV_INSTALL_DIR = '%UV_INSTALL_DIR%'; irm https://astral.sh/uv/install.ps1 | iex"
if errorlevel 1 (
    echo.
    echo   ERROR: Failed to install uv.
    echo   Install it manually: https://docs.astral.sh/uv/getting-started/installation/
    pause
    exit /b 1
)

if not exist "%UV_INSTALL_DIR%\uv.exe" (
    echo.
    echo   ERROR: uv was installed, but uv.exe could not be found.
    pause
    exit /b 1
)
set "UV_CMD=%UV_INSTALL_DIR%\uv.exe"

:uv_found
"%UV_CMD%" --version

REM 2. Sync the project from pyproject.toml and uv.lock.
echo.
echo   [2/3] Syncing the project environment...
if not exist "pyproject.toml" (
    echo   ERROR: pyproject.toml was not found.
    pause
    exit /b 1
)
if not exist "uv.lock" (
    echo   ERROR: uv.lock was not found.
    pause
    exit /b 1
)

"%UV_CMD%" sync --locked --managed-python --python 3.12
if errorlevel 1 (
    echo.
    echo   ERROR: Failed to sync dependencies from uv.lock.
    pause
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo   ERROR: uv did not create .venv correctly.
    pause
    exit /b 1
)
echo          Environment synced from uv.lock.

REM 3. Create the local config from the example when needed.
echo.
echo   [3/3] Checking configuration...
if exist ".env" (
    echo          .env found.
) else if exist ".env.example" (
    copy /y ".env.example" ".env" >nul
    echo          Created .env from .env.example.
    echo          IMPORTANT: Edit .env and fill in your Twitch settings.
) else (
    echo          WARNING: .env.example was not found.
)

echo.
echo   Setup complete.
echo   Edit .env if necessary, then run run.bat.
echo.
pause
endlocal

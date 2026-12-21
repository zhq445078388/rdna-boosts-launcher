@echo off
setlocal EnableExtensions

set "REPO_ROOT=%~dp0"
if "%REPO_ROOT:~-1%"=="\" set "REPO_ROOT=%REPO_ROOT:~0,-1%"

if defined RDNA_LAUNCHER_DATA_DIR (
    set "DATA_DIR=%RDNA_LAUNCHER_DATA_DIR%"
) else if exist "%REPO_ROOT%\runtime\python\python.exe" (
    set "DATA_DIR=%REPO_ROOT%"
) else (
    set "DATA_DIR=%REPO_ROOT%\.local-data"
)

set "PY=%DATA_DIR%\runtime\python\python.exe"
set "PYTHONPATH=%REPO_ROOT%\src"

if exist "%PY%" (
    "%PY%" -m rdna_launcher --stop-server --data-dir "%DATA_DIR%"
    if not errorlevel 1 exit /b 0
)

echo [RDNA-Boosts Launcher] Falling back to taskkill for llama-server.exe...
tasklist /FI "IMAGENAME eq llama-server.exe" 2>nul | find /I "llama-server.exe" >nul
if errorlevel 1 (
    echo [RDNA-Boosts Launcher] No running llama-server.exe found.
    exit /b 0
)

taskkill /F /T /IM llama-server.exe
exit /b %errorlevel%

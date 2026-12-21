@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "REPO_ROOT=%~dp0"
if "%REPO_ROOT:~-1%"=="\" set "REPO_ROOT=%REPO_ROOT:~0,-1%"

set "CLI_DATA_DIR="
set "CONSOLE_MODE=0"
set "SKIP_GUI_DEPS=0"
set "EXPECT_DATA_DIR=0"

:parse_args
if "%~1"=="" goto args_done
if "%EXPECT_DATA_DIR%"=="1" (
    set "CLI_DATA_DIR=%~1"
    set "EXPECT_DATA_DIR=0"
    shift
    goto parse_args
)
if /I "%~1"=="--data-dir" (
    set "EXPECT_DATA_DIR=1"
    shift
    goto parse_args
)
set "_ARG=%~1"
if /I "%_ARG:~0,11%"=="--data-dir=" (
    set "CLI_DATA_DIR=%_ARG:~11%"
    shift
    goto parse_args
)
if /I "%~1"=="--console" set "CONSOLE_MODE=1"
if /I "%~1"=="--selftest" (
    set "CONSOLE_MODE=1"
    set "SKIP_GUI_DEPS=1"
)
if /I "%~1"=="--cli" (
    set "CONSOLE_MODE=1"
    set "SKIP_GUI_DEPS=1"
)
if /I "%~1"=="--info" (
    set "CONSOLE_MODE=1"
    set "SKIP_GUI_DEPS=1"
)
if /I "%~1"=="--stop-server" (
    set "CONSOLE_MODE=1"
    set "SKIP_GUI_DEPS=1"
)
if /I "%~1"=="--help" (
    set "CONSOLE_MODE=1"
    set "SKIP_GUI_DEPS=1"
)
if /I "%~1"=="-h" (
    set "CONSOLE_MODE=1"
    set "SKIP_GUI_DEPS=1"
)
shift
goto parse_args

:args_done
if defined CLI_DATA_DIR (
    set "DATA_DIR=%CLI_DATA_DIR%"
) else if defined RDNA_LAUNCHER_DATA_DIR (
    set "DATA_DIR=%RDNA_LAUNCHER_DATA_DIR%"
) else if exist "%REPO_ROOT%\runtime\python\pythonw.exe" (
    set "DATA_DIR=%REPO_ROOT%"
) else (
    set "DATA_DIR=%REPO_ROOT%\.local-data"
)

if "%DATA_DIR:~-1%"=="\" set "DATA_DIR=%DATA_DIR:~0,-1%"

set "PY=%DATA_DIR%\runtime\python\python.exe"
set "PYW=%DATA_DIR%\runtime\python\pythonw.exe"

set "NEED_BOOTSTRAP=0"
if not exist "%PY%" set "NEED_BOOTSTRAP=1"
if "%NEED_BOOTSTRAP%"=="0" if "%SKIP_GUI_DEPS%"=="0" (
    "%PY%" -c "import PySide6" >nul 2>&1
    if errorlevel 1 set "NEED_BOOTSTRAP=1"
)

if "%NEED_BOOTSTRAP%"=="1" (
    if "%SKIP_GUI_DEPS%"=="1" (
        powershell -NoProfile -ExecutionPolicy Bypass -File "%REPO_ROOT%\scripts\bootstrap_runtime.ps1" -RepoRoot "%REPO_ROOT%" -DataDir "%DATA_DIR%" -SkipGuiDeps
    ) else (
        powershell -NoProfile -ExecutionPolicy Bypass -File "%REPO_ROOT%\scripts\bootstrap_runtime.ps1" -RepoRoot "%REPO_ROOT%" -DataDir "%DATA_DIR%"
    )
    if errorlevel 1 (
        echo [RDNA-Boosts Launcher] Runtime bootstrap failed.
        exit /b 1
    )
)

set "PYTHONPATH=%REPO_ROOT%\src"
set "RDNA_LAUNCHER_DATA_DIR=%DATA_DIR%"

if "%CONSOLE_MODE%"=="1" (
    "%PY%" -m rdna_launcher %*
    exit /b %errorlevel%
)

if exist "%PYW%" (
    start "" "%PYW%" -m rdna_launcher %*
    exit /b 0
)

"%PY%" -m rdna_launcher %*
exit /b %errorlevel%

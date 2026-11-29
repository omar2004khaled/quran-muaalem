@echo off
cd /d "%~dp0"

:: Primary: venv next to this worktree (sibling of _worktree_noisehandle)
set "REPO_ROOT=%~dp0.."
set "PYTHON=%REPO_ROOT%\.venv-noise\Scripts\python.exe"

:: Fallback: venv inside this worktree folder
if not exist "%PYTHON%" (
    set "PYTHON=%~dp0.venv-noise\Scripts\python.exe"
)

if not exist "%PYTHON%" (
    echo Noise demo environment not found.
    echo Looked in:
    echo   %REPO_ROOT%\.venv-noise\Scripts\python.exe
    echo   %~dp0.venv-noise\Scripts\python.exe
    echo See docs\noise_frontend.md for setup instructions.
    pause
    exit /b 1
)

:: PYTHONPATH must include both the worktree src AND the main repo src
set "PYTHONPATH=%~dp0src;%REPO_ROOT%\src"
echo Using Python: %PYTHON%
echo Starting the raw-versus-frontend comparison demo (DeepFilterNet branch)...
echo The page will be available at: http://127.0.0.1:7861
echo Press Ctrl+C to stop.
echo.
"%PYTHON%" "%~dp0scripts\noise_demo_app.py"

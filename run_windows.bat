@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

REM Force PyTorch backend for Hugging Face / Transformers (avoids Keras 3 error)
set "USE_TF=0"
set "USE_TORCH=1"

set "VENV_PY=.venv\Scripts\python.exe"

echo ============================================
echo   QuillQuery - Windows launcher
echo ============================================
echo.

REM --- 1. Create virtual environment ---
if not exist "%VENV_PY%" (
    echo [1/5] Creating virtual environment...
    py -3 -m venv .venv 2>nul
    if errorlevel 1 (
        echo       'py' launcher not found, trying 'python'...
        python -m venv .venv
    )
)

if not exist "%VENV_PY%" (
    echo.
    echo ERROR: Virtual environment creation failed.
    echo        .venv\Scripts\python.exe was not found.
    echo        Install Python 3.10+ from https://python.org
    echo        and make sure "Add python.exe to PATH" was selected.
    pause
    exit /b 1
)
echo [1/5] Virtual environment OK: %VENV_PY%

REM --- 2. Upgrade pip ---
echo [2/5] Upgrading pip inside .venv...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 (
    echo.
    echo ERROR: pip upgrade failed inside the virtual environment.
    pause
    exit /b 1
)

REM --- 3. Install dependencies ---
echo [3/5] Installing dependencies from requirements.txt...
echo       (first run downloads several hundred MB - please wait)
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo ERROR: Dependency installation failed. See messages above.
    pause
    exit /b 1
)

REM --- 4. Configure API key ---
echo [4/5] Checking API key configuration...
if not exist .env (
    copy .env.example .env >nul
)
findstr /C:"your_groq_api_key_here" .env >nul
if not errorlevel 1 (
    echo.
    echo  A Groq API key is required for question answering.
    echo  Get a free key at: https://console.groq.com/keys
    echo.
    set /p GROQ_KEY=Paste your Groq API key here and press Enter:
    > .env echo GROQ_API_KEY=%GROQ_KEY%
    echo  Saved to .env
) else (
    echo  .env already contains a key - skipping.
)
echo.

REM --- 5. Diagnostics + launch ---
echo [5/5] Diagnostics...
"%VENV_PY%" -c "import sys; print('Python executable:', sys.executable); exit(0 if '.venv' in sys.executable.replace('/','\\') else 1)"
if errorlevel 1 (
    echo.
    echo ERROR: Python is not running from the project .venv.
    pause
    exit /b 1
)
"%VENV_PY%" -c "import sentence_transformers, transformers; print('sentence-transformers', sentence_transformers.__version__); print('transformers', transformers.__version__)"
if errorlevel 1 (
    echo.
    echo ERROR: sentence-transformers / transformers failed to import.
    echo        This usually means a broken or incomplete install - re-run this script.
    pause
    exit /b 1
)
echo       Backend env: USE_TF=%USE_TF% USE_TORCH=%USE_TORCH%
echo.
echo Starting QuillQuery from the project virtual environment...
echo Open the URL shown below in your browser.
echo Press Ctrl+C in this window to stop the app.
echo.

"%VENV_PY%" -m streamlit run streamlit_app.py

pause

@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo   QuillQuery - Windows launcher
echo ============================================
echo.

REM --- 1. Create virtual environment ---
if not exist .venv (
    echo [1/4] Creating virtual environment...
    py -3 -m venv .venv 2>nul
    if errorlevel 1 (
        python -m venv .venv
    )
) else (
    echo [1/4] Virtual environment already exists.
)

call .venv\Scripts\activate.bat

REM --- 2. Install dependencies ---
echo [2/4] Installing dependencies (first run takes a few minutes)...
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo ERROR: Dependency installation failed. Check the messages above.
    pause
    exit /b 1
)

REM --- 3. Configure API key ---
echo [3/4] Checking API key configuration...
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

REM --- 4. Launch ---
echo [4/4] Starting QuillQuery...
echo  Open the URL shown below in your browser.
echo  Press Ctrl+C in this window to stop the app.
echo.
streamlit run streamlit_app.py
pause

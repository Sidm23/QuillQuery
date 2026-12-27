#!/usr/bin/env bash
# QuillQuery - macOS / Linux launcher
# Creates .venv, installs dependencies, configures the Groq API key,
# and launches the Streamlit app - all without manual steps.
set -euo pipefail
cd "$(dirname "$0")"

# Force PyTorch backend for Hugging Face / Transformers (avoids Keras 3 error)
export USE_TF=0
export USE_TORCH=1

VENV_PY=".venv/bin/python"

echo "============================================"
echo "  QuillQuery - macOS / Linux launcher"
echo "============================================"
echo

# --- 0. Find a Python 3.11+ interpreter (prefer 3.11/3.12/3.13) ---
PY_CMD=""
for cand in python3.11 python3.12 python3.13 python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then
        if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3,11) else 1)' 2>/dev/null; then
            PY_CMD="$cand"
            break
        fi
    fi
done

if [ -z "$PY_CMD" ]; then
    echo
    echo "ERROR: No compatible Python found."
    echo
    echo "  QuillQuery requires Python 3.11 or newer (3.10 is not supported)."
    echo "  Install it from your package manager or https://python.org"
    echo "  then run this script again."
    echo
    exit 1
fi

echo "[0/6] Using Python: $PY_CMD ($("$PY_CMD" --version 2>&1))"
echo

# --- 1. Create virtual environment ---
if [ ! -x "$VENV_PY" ]; then
    echo "[1/6] Creating virtual environment with $PY_CMD..."
    "$PY_CMD" -m venv .venv
else
    echo "[1/6] Virtual environment already exists."
fi

if [ ! -x "$VENV_PY" ]; then
    echo
    echo "ERROR: Virtual environment creation failed."
    echo "       .venv/bin/python was not found."
    exit 1
fi
echo "[1/6] Virtual environment OK: $VENV_PY"

# --- 2. Upgrade pip ---
echo "[2/6] Upgrading pip inside .venv..."
"$VENV_PY" -m pip install --upgrade pip

# --- 3. Install dependencies ---
echo "[3/6] Installing dependencies from requirements.txt..."
echo "      (first run downloads several hundred MB - please wait)"
"$VENV_PY" -m pip install -r requirements.txt

# --- 4. Configure API key ---
echo "[4/6] Checking API key configuration..."
if [ ! -f .env ]; then
    cp .env.example .env
fi
if grep -q "your_groq_api_key_here" .env; then
    echo
    echo "  A Groq API key is required for question answering."
    echo "  Get a free key at: https://console.groq.com/keys"
    echo
    read -rsp "Paste your Groq API key here and press Enter: " GROQ_KEY
    echo
    printf 'GROQ_API_KEY=%s\n' "$GROQ_KEY" > .env
    echo "  Saved to .env (key was not displayed)."
else
    echo "  .env already contains a key - skipping."
fi
echo

# --- 5. Diagnostics ---
echo "[5/6] Diagnostics..."
"$VENV_PY" -c "import sys; print('Python executable:', sys.executable); sys.exit(0 if '.venv' in sys.executable else 1)" || {
    echo
    echo "ERROR: Python is not running from the project .venv."
    exit 1
}
"$VENV_PY" -c "import sentence_transformers, transformers; print('sentence-transformers', sentence_transformers.__version__); print('transformers', transformers.__version__)" || {
    echo
    echo "ERROR: sentence-transformers / transformers failed to import."
    echo "       This usually means a broken or incomplete install - re-run this script."
    exit 1
}
echo "      Backend env: USE_TF=$USE_TF USE_TORCH=$USE_TORCH"
echo

# --- 6. Launch ---
echo "[6/6] Starting QuillQuery from the project virtual environment..."
echo "      Open the URL shown below in your browser."
echo "      Press Ctrl+C in this window to stop the app."
echo
exec "$VENV_PY" -m streamlit run streamlit_app.py

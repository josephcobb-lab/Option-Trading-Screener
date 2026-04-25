#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -d ".venv" ]]; then
  echo "[setup] Creating virtual environment..."
  python -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "[setup] Installing dependencies..."
python -m pip install -r requirements.txt >/dev/null

echo "[run] Starting web app..."
echo "Open: http://localhost:8501"
PYTHONPATH=src streamlit run src/options_screener/web_app.py

#!/usr/bin/env bash
# One-command local launcher for Sea-Tac Tomorrow (Streamlit demo app).
set -euo pipefail

cd "$(dirname "$0")"

# 1. Create Python 3.12 venv if missing (prefers uv, falls back to python3)
if [ ! -d ".venv" ]; then
  if command -v uv >/dev/null 2>&1; then
    echo "Creating Python 3.12 virtualenv with uv..."
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -r requirements.txt
  else
    echo "Creating virtualenv with python3..."
    python3 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -r requirements.txt
  fi
fi

# 2. Wait for Streamlit before opening a private Chrome app window (macOS).
# The opener times out after 60 seconds; Streamlit remains in the foreground.
(
  for attempt in {1..60}; do
    if curl --fail --silent --max-time 1 http://localhost:8501/_stcore/health >/dev/null; then
      open -na "Google Chrome" --args --incognito --app=http://localhost:8501
      exit
    fi
    sleep 1
  done
  echo "Chrome did not open: app was not ready. Open http://localhost:8501 manually."
) &

# 3. Launch offline-safe Streamlit without opening a second browser tab.
echo "Launching Sea-Tac Tomorrow at http://localhost:8501 ..."
exec .venv/bin/streamlit run app.py --server.headless true --server.port 8501

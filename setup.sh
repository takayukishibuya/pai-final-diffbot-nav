#!/usr/bin/env bash
# Create a virtual environment, install the package with all extras and run the sanity check (about 5 min).
set -eo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
mkdir -p logs
PY=$(command -v python3.12 || command -v python3.13 || command -v python3.11 || command -v python3)
echo "using $PY ($($PY --version))"
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
python scripts/check_env.py 2>&1 | tee logs/check_env.txt

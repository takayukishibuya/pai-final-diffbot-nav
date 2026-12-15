#!/usr/bin/env bash
# Sanity check -> training -> evaluation, in one go (about 15 min on a laptop CPU).
# Change the training length with:  STEPS=1000000 bash run_all.sh
set -eo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
python scripts/check_env.py 2>&1 | tee logs/check_env.txt
python scripts/train.py --steps "${STEPS:-1500000}" --envs "${ENVS:-8}" 2>&1 | tee logs/train.txt
python scripts/evaluate.py --episodes 300 2>&1 | tee logs/evaluate.txt
echo "done: results/"

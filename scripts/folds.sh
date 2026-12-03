#!/usr/bin/env bash
# The four folds of one config, one after the other, then their out-of-fold RMSE (scripts/oof.py).
#
#     scripts/folds.sh configs/<name>.yaml models/<name>
#
# Runs the checks first (scripts/sanity.py), so a config that cannot learn stops here. Natively:
# PYTHON names the interpreter (default: python on PATH); .env is loaded if it exists; PYTHONPATH
# is set to the repository root as the Docker image sets it. In Docker, prefix the command with
# docker compose run --rm dev.
set -euo pipefail
cd "$(dirname "$0")/.."
config=${1:?usage: scripts/folds.sh configs/<name>.yaml models/<name>}
out=${2:?usage: scripts/folds.sh configs/<name>.yaml models/<name>}
PYTHON=${PYTHON:-python}
if [ -f .env ]; then set -a; . ./.env; set +a; fi
export PYTHONPATH=.
export PYTHONUNBUFFERED=1

"$PYTHON" scripts/sanity.py --config "$config"
for k in 0 1 2 3; do
    "$PYTHON" -m src.train --fold "$k" --config "$config" --out "$out"
done
"$PYTHON" scripts/oof.py "$out"

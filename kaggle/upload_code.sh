#!/usr/bin/env bash
# Upload the committed code (git HEAD: src/, configs/, scripts/, kaggle/, pseudo/; never data, models or .env) as a new
# version of the private Kaggle dataset $CODE_DATASET, as kaggle/push.sh does before it starts a kernel; for the Colab
# worker (kaggle/colab.sh), which runs whatever code that dataset holds when it starts a job.
set -euo pipefail
cd "$(dirname "$0")/.."
. kaggle/kaggle.env
KAGGLE=${KAGGLE:-kaggle}
CODE_DATASET=${CODE_DATASET:-snap-code}
[ -z "$(git status --porcelain src configs scripts kaggle)" ] || { echo "commit src/, configs/, scripts/, kaggle/ first"; exit 1; }
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/code"
git archive --format=zip -o "$tmp/code/code.zip" HEAD src configs scripts kaggle requirements.txt $(git ls-tree -d --name-only HEAD pseudo 2>/dev/null)
cat > "$tmp/code/dataset-metadata.json" <<JSON
{"title": "$CODE_DATASET", "id": "$KAGGLE_USER/$CODE_DATASET", "licenses": [{"name": "CC0-1.0"}]}
JSON
"$KAGGLE" datasets version -p "$tmp/code" -m "$(git log --oneline -1)" | tail -1

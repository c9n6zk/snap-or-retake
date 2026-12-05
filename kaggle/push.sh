#!/usr/bin/env bash
# The four folds of a config on Kaggle's two T4 GPUs, from the laptop:
#
#     kaggle/push.sh configs/<name>.yaml models/<name> [kernel-slug] [folds]
#
# folds: "0,1,2,3" (default, the four fold runs and their out-of-fold RMSE) or "all" (one run on
# every photograph: the final model of the recipe, with its test predictions).
#
# 1. uploads the committed code (git HEAD: src/, configs/, scripts/, kaggle/; never data, models or
#    .env) as a new version of the private Kaggle dataset $CODE_DATASET (created on first use);
# 2. writes JOB into a copy of kaggle/run.py and pushes it as a private GPU script kernel named
#    after the config (or kernel-slug), with the competition, the training dataset, the code
#    dataset and the weights dataset as its inputs.
# Then: kaggle kernels status <user>/<slug>; kaggle kernels output <user>/<slug> -p models/<name>
# Settings come from kaggle/kaggle.env (KAGGLE_USER, TRAIN_DATASET, WEIGHTS_DATASET, KAGGLE command).
set -euo pipefail
cd "$(dirname "$0")/.."
config=${1:?usage: kaggle/push.sh configs/<name>.yaml models/<name> [kernel-slug]}
out=${2:?usage: kaggle/push.sh configs/<name>.yaml models/<name> [kernel-slug]}
slug=${3:-snap-$(basename "$config" .yaml | tr '_' '-')}
folds=${4:-0,1,2,3}          # "all": one run on every photograph, the final model of the recipe
. kaggle/kaggle.env
KAGGLE=${KAGGLE:-kaggle}
CODE_DATASET=${CODE_DATASET:-snap-code}
[ -z "$(git status --porcelain src configs scripts kaggle)" ] || { echo "commit src/, configs/, scripts/, kaggle/ first: the kernel runs git HEAD"; exit 1; }

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# 1. the code dataset
mkdir -p "$tmp/code"
git archive --format=zip -o "$tmp/code/code.zip" HEAD src configs scripts kaggle requirements.txt $(git ls-tree -d --name-only HEAD pseudo 2>/dev/null)
cat > "$tmp/code/dataset-metadata.json" <<JSON
{"title": "$CODE_DATASET", "id": "$KAGGLE_USER/$CODE_DATASET", "licenses": [{"name": "CC0-1.0"}]}
JSON
if "$KAGGLE" datasets list --mine 2>/dev/null | grep -q "^$KAGGLE_USER/$CODE_DATASET "; then
    "$KAGGLE" datasets version -p "$tmp/code" -m "$(git log --oneline -1)"
else
    "$KAGGLE" datasets create -p "$tmp/code"
fi
sleep 30     # a new version takes a moment to become usable as an input

# 2. the kernel
mkdir -p "$tmp/kernel"
python3 - "$config" "$out" "$tmp/kernel/run.py" "$folds" <<'PY'
import re, sys
config, out, dst, folds = sys.argv[1:]
folds = '["all"]' if folds == "all" else "[" + ", ".join(folds.split(",")) + "]"
src = open("kaggle/run.py", encoding="utf-8").read()
job = f'JOB = {{"config": "{config}", "out": "{out}",\n       "folds": {folds}, "num_workers": 2}}   # <- written by kaggle/push.sh'
src, n = re.subn(r'JOB = \{.*?\}   # <- written by kaggle/push.sh', job, src, count=1, flags=re.S)
assert n == 1
open(dst, "w", encoding="utf-8").write(src)
PY
sources="\"$KAGGLE_USER/$CODE_DATASET\", \"$TRAIN_DATASET\""
[ -n "${WEIGHTS_DATASET:-}" ] && sources="$sources, \"$WEIGHTS_DATASET\""
# a config that reads rectified sheets (data.sheet) needs the corner detector's weights: a dataset of their own
grep -q "^  sheet:" "$config" && sources="$sources, \"${SHEET_DATASET:?data.sheet: set SHEET_DATASET in kaggle/kaggle.env}\""
cat > "$tmp/kernel/kernel-metadata.json" <<JSON
{
  "id": "$KAGGLE_USER/$slug",
  "title": "$slug",
  "code_file": "run.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": "true",
  "enable_gpu": "true",
  "enable_tpu": "false",
  "enable_internet": "${KAGGLE_INTERNET:-true}",
  "dataset_sources": [$sources],
  "competition_sources": ["snap-or-retake"],
  "kernel_sources": [],
  "model_sources": []
}
JSON
result=$("$KAGGLE" kernels push -p "$tmp/kernel" --accelerator NvidiaTeslaT4 2>&1)
echo "$result"
echo "$result" | grep -qi "error" && { echo "not pushed (Kaggle allows 2 batch GPU sessions at a time: wait for one to finish)"; exit 1; }
echo "pushed $KAGGLE_USER/$slug: $config -> $out"
echo "status:  $KAGGLE kernels status $KAGGLE_USER/$slug"
echo "results: $KAGGLE kernels output $KAGGLE_USER/$slug -p $out"

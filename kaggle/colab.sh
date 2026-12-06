#!/usr/bin/env bash
# Steer the Colab worker (kaggle/colab_worker.py, started once in kaggle/colab_worker.ipynb) from the laptop:
#
#     kaggle/colab.sh add <job-id> configs/<name>.yaml models/<name> [0,1,2,3|all]   # queue a job
#     kaggle/colab.sh list                                                          # the queue
#     kaggle/colab.sh status <job-id>                                               # its status.json
#     kaggle/colab.sh fetch <job-id>                                                # its results into models/, submissions/
#
# The queue is data/work/colab/jobs.json, uploaded as a new version of the private dataset <user>/snap-colab-queue;
# the worker runs every job it has not done yet, oldest first, on the latest code of <user>/snap-code (kaggle/push.sh
# uploads it: run push.sh, or upload the code the same way, before queueing a job that needs new code).
# A job's results are the private dataset <user>/snap-colab-<job-id>, versioned after every fold.
set -euo pipefail
cd "$(dirname "$0")/.."
. kaggle/kaggle.env
KAGGLE=${KAGGLE:-kaggle}
Q=data/work/colab
mkdir -p "$Q"
[ -f "$Q/jobs.json" ] || echo "[]" > "$Q/jobs.json"
cmd=${1:?usage: kaggle/colab.sh add|list|status|fetch ...}

case "$cmd" in
add)
    id=${2:?job id}; config=${3:?config}; out=${4:?out}; folds=${5:-0,1,2,3}
    [ -f "$config" ] || { echo "no $config"; exit 1; }
    git ls-files --error-unmatch "$config" > /dev/null 2>&1 || { echo "commit $config first (and upload the code)"; exit 1; }
    python3 - "$Q/jobs.json" "$id" "$config" "$out" "$folds" <<'PY'
import json, sys
path, id_, config, out, folds = sys.argv[1:]
jobs = json.load(open(path))
assert id_ not in [j["id"] for j in jobs], f"job {id_} is queued already"
jobs.append({"id": id_, "config": config, "out": out, "folds": folds})
json.dump(jobs, open(path, "w"), indent=1)
PY
    cat > "$Q/dataset-metadata.json" <<JSON
{"title": "snap-colab-queue", "id": "$KAGGLE_USER/snap-colab-queue", "licenses": [{"name": "CC0-1.0"}]}
JSON
    if "$KAGGLE" datasets files "$KAGGLE_USER/snap-colab-queue" > /dev/null 2>&1; then
        "$KAGGLE" datasets version -p "$Q" -m "add $id" -q
    else
        "$KAGGLE" datasets create -p "$Q" -q
    fi
    echo "queued $id: $config -> $out (folds $folds)"
    ;;
list)
    cat "$Q/jobs.json"
    ;;
status)
    id=${2:?job id}
    tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
    if "$KAGGLE" datasets download "$KAGGLE_USER/snap-colab-$id" -f status.json -p "$tmp" -q > /dev/null 2>&1; then
        cat "$tmp"/status.json* 2>/dev/null || (cd "$tmp" && unzip -o -q ./*.zip && cat status.json)
    else
        echo "no results yet for $id (the worker has not started it, or Kaggle is still processing the upload)"
    fi
    ;;
fetch)
    id=${2:?job id}
    out=$(python3 -c "import json,sys; print([j['out'] for j in json.load(open('$Q/jobs.json')) if j['id']=='$id'][0])")
    tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
    "$KAGGLE" datasets download "$KAGGLE_USER/snap-colab-$id" -p "$tmp" --unzip -q
    for z in "$tmp"/*.zip; do { [ -e "$z" ] && unzip -o -q "$z" -d "$tmp/$(basename "$z" .zip)" && rm "$z"; } || true; done   # folders came zipped
    mkdir -p "$out/colab_logs" submissions pseudo
    find "$tmp" -maxdepth 1 -type f \( -name "*.pt" -o -name "*_val.csv" -o -name "*_log.csv" \) -exec cp {} "$out/" \;
    find "$tmp" -maxdepth 1 -type f \( -name "fold*.log" -o -name "*.txt" -o -name "status.json" \) -exec cp {} "$out/colab_logs/" \;
    if [ -d "$tmp/tta" ]; then mkdir -p "${out}_tta" && cp "$tmp"/tta/*_val.csv "${out}_tta/"; fi
    if [ -d "$tmp/submissions" ]; then
        for f in "$tmp"/submissions/*.csv; do
            case "$(basename "$f")" in *_fold[0-3].csv) cp "$f" pseudo/ ;; *) cp "$f" submissions/ ;; esac
        done
    fi
    cat "$out/colab_logs/status.json"; cat "$out"/colab_logs/oof*.txt 2>/dev/null | grep -E "out-of-fold" || true
    ;;
*)
    echo "usage: kaggle/colab.sh add|list|status|fetch ..."; exit 1
    ;;
esac

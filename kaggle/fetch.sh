#!/usr/bin/env bash
# Wait for a Kaggle kernel pushed by kaggle/push.sh to finish, then fetch its out/ into models/<name>:
#
#     kaggle/fetch.sh <kernel-slug> models/<name>
#
# Polls the status every minute; on completion downloads the kernel's output into a temporary folder and
# copies out/ (the fold checkpoints, logs and validation files, tta/, submissions/) into models/<name>
# (tta/*_val.csv go to models/<name>_tta, submissions/*.csv to submissions/). Prints the out-of-fold lines
# and the end of the kernel's log.
set -euo pipefail
cd "$(dirname "$0")/.."
slug=${1:?usage: kaggle/fetch.sh <kernel-slug> models/<name>}
out=${2:?usage: kaggle/fetch.sh <kernel-slug> models/<name>}
. kaggle/kaggle.env
KAGGLE=${KAGGLE:-kaggle}
ref="$KAGGLE_USER/$slug"
until st=$("$KAGGLE" kernels status "$ref" 2>&1) && ! echo "$st" | grep -qE "RUNNING|QUEUED"; do sleep 60; done
echo "$(date '+%H:%M:%S') $st"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"$KAGGLE" kernels output "$ref" -p "$tmp" | tail -1
mkdir -p "$out"
if [ -d "$tmp/out" ]; then
    find "$tmp/out" -maxdepth 1 -type f -exec cp {} "$out/" \;
    if [ -d "$tmp/out/tta" ]; then mkdir -p "${out}_tta" && cp "$tmp/out/tta/"*_val.csv "${out}_tta/"; fi
    if [ -d "$tmp/out/submissions" ]; then
        mkdir -p submissions pseudo
        for f in "$tmp/out/submissions/"*.csv; do
            case "$(basename "$f")" in *_fold[0-3].csv) cp "$f" pseudo/ ;; *) cp "$f" submissions/ ;; esac
        done
    fi
fi
ls "$out"
python3 - "$tmp" <<'PY'
import glob, json, sys
for f in glob.glob(sys.argv[1] + "/*.log"):
    try:
        rows = json.load(open(f))
    except Exception:
        continue
    lines = [r["data"].rstrip() for r in rows if r.get("stream_name") in ("stdout", "stderr")]
    print("\n".join(l for l in lines if "out-of-fold" in l or "validation RMSE" in l or "rror" in l or "FAIL" in l or "done:" in l))
    print("--- last lines ---"); print("\n".join(lines[-12:]))
PY

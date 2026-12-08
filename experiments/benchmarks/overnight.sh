#!/bin/sh
# Start from the archived run directory, or set ARCHIVE to its exported .tar.gz.
set -eu
cd "$(dirname "$0")/../.."
py=${PYTHON:-.venv-bench/bin/python}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=SOOK WANDB_CONSOLE=off
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
archive=${ARCHIVE:-experiments/runs/bench/Qwen3-8B}
out=${OUT:-experiments/runs/overnight-20261208}
only=${ONLY:-all}
if [ -f "$archive" ]; then
    stage=$(mktemp -d)
    trap 'rm -rf "$stage"' EXIT
    "$py" - "$archive" "$stage" <<'PY'
from pathlib import Path
import sys,tarfile
with tarfile.open(sys.argv[1],"r:gz") as tar:
    for item in tar:
        name = Path(item.name)
        if not (item.isfile() and name.parts[0] == "Qwen3-8B" and ".." not in name.parts):
            raise ValueError("Unexpected member of archive")
        tar.extract(item,sys.argv[2],filter="data")
PY
    archive="$stage/Qwen3-8B"
fi
test -d "$archive" || { echo "Missing archive: $archive" >&2; exit 1; }
datasets="atoke memconflict"
if [ "$only" != p1 ]; then datasets="$datasets longmemeval memoryagentbench minteval"; fi
for dataset in $datasets; do
    "$py" scripts/fetch_external.py --datasets "$dataset" || echo "Could not prepare $dataset" >&2
done
set -- run --archive "$archive" --output "$out" --only "$only" --device "${JUDGE_DEVICE:-cpu}"
if [ -n "${COMPARISONS:-}" ]; then set -- "$@" --comparisons "$COMPARISONS"; fi
if [ "${EXTRA_ARMS:-0}" = 1 ]; then set -- "$@" --extra-arms; fi
"$py" -m evaluation.overnight "$@"

#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
py=${PYTHON:-./.venv/bin/python}
if [ ! -x "$py" ] && ! command -v "$py" >/dev/null 2>&1; then py=python3; fi
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
out=${RUN_DIR:-experiments/runs/starter}
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-$(basename "$out")}"
for version in factual fictional; do
    "$py" -m sook.pipeline evaluate --data "data/processed/timeconflict/$version.jsonl" \
        --model "$out/gate.json" --output "$out/timeconflict_$version"
done
"$py" -m evaluation.longmemeval_retrieval --output "$out/longmemeval_retrieval"

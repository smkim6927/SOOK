#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
py=${PYTHON:-./.venv/bin/python}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
out=${RUN_DIR:-experiments/runs/starter}
for version in factual fictional; do
    "$py" -m sook.pipeline evaluate --data "data/processed/timeconflict/$version.jsonl" \
        --model "$out/gate.json" --output "$out/timeconflict_$version"
done
"$py" -m evaluation.longmemeval_retrieval --output "$out/longmemeval_retrieval"

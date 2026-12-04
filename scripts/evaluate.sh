#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
py=${PYTHON:-./.venv/bin/python}
if [ ! -x "$py" ] && ! command -v "$py" >/dev/null 2>&1; then py=python3; fi
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
out=${RUN_DIR:-experiments/runs/starter}
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-$(basename "$out")}"
data=${DATA_DIR:-data/processed/timelinegen}
"$py" -m sook.pipeline generate --seed "${SEED:-911}" --families "${FAMILIES:-30}" --output "$data"
"$py" -m sook.pipeline fit --seed "${SEED:-911}" --data "$data/train.jsonl" --output "$out/gate.json"
for split in dev test; do
    "$py" -m sook.pipeline evaluate --data "$data/$split.jsonl" --model "$out/gate.json" --output "$out/$split"
done

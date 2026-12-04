#!/bin/sh
# Paired SFT protocol from experiments/paired-sft.md, then base/adapted on the stress timelines.
# Usage: sh experiments/audit/run_qwen.sh [families per stress scenario, default 3]
# The same --eval-families seed selects the same stress families for the base and adapted model.
set -eu
cd "$(dirname "$0")/../.."
py=${PYTHON:-./.venv/bin/python}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
out=${RUN_DIR:-experiments/runs}
k=${1:-3}
sft="$py -m sook.paired_sft"
test=data/processed/timelinegen/test.jsonl
[ -f experiments/runs/audit/ood/jitter.jsonl ] || "$py" experiments/audit/ood_stress.py
[ -f "$out/sft-911/adapter/adapter_model.safetensors" ] || $sft train --train-probes e2e4 --output "$out/sft-911"
[ -f "$out/sft-911-test-base/base/metrics.json" ] || $sft evaluate --data "$test" --output "$out/sft-911-test-base"
[ -f "$out/sft-911-test/adapted/metrics.json" ] || \
    $sft evaluate --data "$test" --adapter "$out/sft-911/adapter" --output "$out/sft-911-test"
for s in jitter chain postpone unlinked distractors; do
    data=experiments/runs/audit/ood/$s.jsonl
    [ -f "$out/sft-911-ood-$s-base/base/metrics.json" ] || \
        $sft evaluate --data "$data" --eval-families "$k" --output "$out/sft-911-ood-$s-base"
    [ -f "$out/sft-911-ood-$s/adapted/metrics.json" ] || \
        $sft evaluate --data "$data" --eval-families "$k" --adapter "$out/sft-911/adapter" --output "$out/sft-911-ood-$s"
done

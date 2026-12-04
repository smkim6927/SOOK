#!/bin/sh
# Varied-story TimelineGen: CPU methods, then Qwen3-1.7B SFT with all probes on the fixed and
# the varied training split. Steps whose metrics already exist are skipped.
# Usage: sh experiments/stories/run.sh [cpu]   (cpu: stop after the CPU methods)
set -eu
cd "$(dirname "$0")/../.."
py=${PYTHON:-./.venv/bin/python}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
out=${RUN_DIR:-experiments/runs}
fixed=data/processed/timelinegen
data=data/processed/timelinegen-stories
"$py" -m sook.pipeline generate --seed 911 --families 30 --output "$data" \
    --stories retro chain distractors --heldout-stories postpone unlinked --heldout-families 10
"$py" -m sook.pipeline fit --seed 911 --data "$data/train.jsonl" --output "$out/stories/gate.json"
for split in dev test heldout; do
    "$py" -m sook.pipeline evaluate --data "$data/$split.jsonl" --model "$out/stories/gate.json" \
        --output "$out/stories/$split"
done
[ "${1:-}" = cpu ] && exit 0
sft="$py -m sook.paired_sft"
done_() { [ -f "$1/metrics.json" ]; }
# 1. Fixed story, all probes: isolates adding abstention and conditional targets.
done_ "$out/sft-911-all/adapted" || $sft train --output "$out/sft-911-all"
done_ "$out/sft-911-all-test/adapted" || \
    $sft evaluate --data "$fixed/test.jsonl" --adapter "$out/sft-911-all/adapter" --output "$out/sft-911-all-test"
# 2. Varied stories, all probes.
done_ "$out/sft-stories/adapted" || $sft train --train "$data/train.jsonl" --data "$data/dev.jsonl" \
    --output "$out/sft-stories"
for split in test heldout; do
    done_ "$out/sft-stories-$split-base/base" || \
        $sft evaluate --data "$data/$split.jsonl" --output "$out/sft-stories-$split-base"
    for run in sft-stories sft-911-all sft-911; do
        done_ "$out/$run-on-stories-$split/adapted" || $sft evaluate --data "$data/$split.jsonl" \
            --adapter "$out/$run/adapter" --output "$out/$run-on-stories-$split"
    done
done
done_ "$out/sft-stories-on-fixed-test/adapted" || $sft evaluate --data "$fixed/test.jsonl" \
    --adapter "$out/sft-stories/adapter" --output "$out/sft-stories-on-fixed-test"
# 3. Same varied training for three epochs.
done_ "$out/sft-stories-3ep/adapted" || $sft train --train "$data/train.jsonl" --data "$data/dev.jsonl" \
    --epochs 3 --output "$out/sft-stories-3ep"
for split in test heldout; do
    done_ "$out/sft-stories-3ep-on-stories-$split/adapted" || $sft evaluate --data "$data/$split.jsonl" \
        --adapter "$out/sft-stories-3ep/adapter" --output "$out/sft-stories-3ep-on-stories-$split"
done

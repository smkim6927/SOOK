#!/bin/sh
# TimelineGen-NL: notices instead of fields. CPU readers first, then Qwen3-1.7B trained on the
# seen wording and scored on seen and unseen wording, three seeds. Finished steps are skipped.
# Usage: sh experiments/nl/run.sh [cpu]   (cpu: stop after the notice readers)
set -eu
cd "$(dirname "$0")/../.."
py=${PYTHON:-./.venv/bin/python}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
out=${RUN_DIR:-experiments/runs}/nl
data=data/processed/timelinegen-stories
nl=data/processed/timelinegen-stories-nl
"$py" -m sook.pipeline generate --seed 911 --families 30 --output "$data" \
    --stories retro chain distractors --heldout-stories postpone unlinked --heldout-families 10
"$py" -m benchmarks.timelinegen.narrate --data "$data" --output "$nl"
splits="test test-unseen heldout heldout-unseen"
for split in $splits; do
    "$py" -m sook.pipeline evaluate --data "$nl/$split.jsonl" --output "$out/readers/$split"
done
[ "${1:-}" = cpu ] && exit 0
sft="$py -m sook.paired_sft"
done_() { [ -f "$1/metrics.json" ]; }
for split in $splits; do
    done_ "$out/base-$split/base" || $sft evaluate --data "$nl/$split.jsonl" --output "$out/base-$split"
done
for seed in 911 1 2; do
    done_ "$out/sft-$seed/adapted" || $sft train --seed "$seed" --train "$nl/train.jsonl" \
        --data "$nl/dev.jsonl" --output "$out/sft-$seed"
    for split in $splits; do
        done_ "$out/sft-$seed-$split/adapted" || $sft evaluate --data "$nl/$split.jsonl" \
            --adapter "$out/sft-$seed/adapter" --output "$out/sft-$seed-$split"
    done
done
# Family-level comparison of the first seed with the seen-wording rule reader on unseen wording.
"$py" -m evaluation.compare --a "$out/sft-911-test-unseen/adapted/predictions.jsonl:paired_sft" \
    --b "$out/readers/test-unseen/predictions.jsonl:nl_rule_seen"

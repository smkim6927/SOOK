#!/bin/sh
# TimelineGen-NL: notices instead of fields. Finished steps are skipped.
#   cpu  notice readers, field scores and the field-error curve (minutes, any machine)
#   llm  + prompted Qwen3 reader, 0-shot and 4-shot, on the decisive splits (needs HF; CPU works)
#   all  + end-to-end Qwen3-1.7B selector trained on discourse notices, three seeds
# Usage: sh experiments/nl/run.sh [cpu|llm|all]   (default all)
set -eu
cd "$(dirname "$0")/../.."
stage=${1:-all}
py=${PYTHON:-./.venv/bin/python}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
out=${RUN_DIR:-experiments/runs}/nl
data=data/processed/timelinegen-stories
nl=data/processed/timelinegen-stories-nl
"$py" -m sook.pipeline generate --seed 911 --families 30 --output "$data" \
    --stories retro chain distractors --heldout-stories postpone unlinked --heldout-families 10
"$py" -m benchmarks.timelinegen.narrate --data "$data" --output "$nl"
mkdir -p "$out/readers" "$out/noise"
splits="test test-unseen test-discourse test-discourse-unseen heldout heldout-unseen heldout-discourse heldout-discourse-unseen"
for split in $splits; do
    "$py" -m sook.pipeline evaluate --data "$nl/$split.jsonl" --output "$out/readers/$split"
done
for split in $splits; do echo "$nl/$split.jsonl"; done | xargs "$py" -m evaluation.fields --data > "$out/readers/fields.txt"
for split in test heldout; do
    "$py" -m evaluation.noise --data "$data/$split.jsonl" --output "$out/noise/$split" > "$out/noise/$split.md"
done
[ "$stage" = cpu ] && exit 0

done_() { [ -f "$1/metrics.json" ]; }
# The decisive check (plan Gate R1): does a prompted reader already match the structure oracle?
for shots in 0 4; do
    for split in test-unseen test-discourse-unseen heldout-discourse-unseen; do
        done_ "$out/llm-$shots/$split" || "$py" -m baselines.llm_reader --data "$nl/$split.jsonl" \
            --output "$out/llm-$shots/$split" --shots "$shots" --shots-from "$nl/train-discourse.jsonl"
    done
done
[ "$stage" = llm ] && exit 0

sft="$py -m sook.paired_sft"
for split in $splits; do
    done_ "$out/base-$split/base" || $sft evaluate --data "$nl/$split.jsonl" --output "$out/base-$split"
done
for seed in 911 1 2; do
    done_ "$out/sft-$seed/adapted" || $sft train --seed "$seed" --train "$nl/train-discourse.jsonl" \
        --data "$nl/dev-discourse.jsonl" --output "$out/sft-$seed"
    for split in $splits; do
        done_ "$out/sft-$seed-$split/adapted" || $sft evaluate --data "$nl/$split.jsonl" \
            --adapter "$out/sft-$seed/adapter" --output "$out/sft-$seed-$split"
    done
done
# Family-level comparisons on the hardest split: E2 triplets and E4 pairs as whole units.
for unit in query switch pair; do
    "$py" -m evaluation.compare --unit "$unit" \
        --a "$out/sft-911-test-discourse-unseen/adapted/predictions.jsonl:paired_sft" \
        --b "$out/readers/test-discourse-unseen/predictions.jsonl:nl_generic"
done

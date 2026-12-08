#!/bin/sh
# TimelineGen-NL v2: notices instead of fields, 150 + 20 families. Finished steps are skipped.
#   cpu  data, notice readers, field scores, field-error curves (about a minute, any machine)
#   gpu  + prompted Qwen3-1.7B and Qwen3-8B readers (0 and 4 worked examples) and the end-to-end
#        Qwen3-1.7B selector trained on discourse notices, three seeds (one A100 40GB, a few hours)
# Writes experiments/nl/results.md; commit that file to bring results back.
# Usage: sh experiments/nl/run.sh [cpu|gpu]   (default gpu)
set -eu
cd "$(dirname "$0")/../.."
stage=${1:-gpu}
py=${PYTHON:-./.venv/bin/python}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
out=${RUN_DIR:-experiments/runs}/nl-v2
data=data/processed/timelinegen-v2
nl=data/processed/timelinegen-v2-nl
"$py" -m sook.pipeline generate --seed 911 --families 150 --output "$data" \
    --stories retro chain distractors linked followup --heldout-stories postpone unlinked --heldout-families 20
"$py" -m benchmarks.timelinegen.narrate --data "$data" --output "$nl"
mkdir -p "$out/readers" "$out/noise"
splits="test test-unseen test-discourse test-discourse-unseen heldout heldout-unseen heldout-discourse heldout-discourse-unseen"
for split in $splits; do
    [ -f "$out/readers/$split/metrics.json" ] || "$py" -m sook.pipeline evaluate --data "$nl/$split.jsonl" --output "$out/readers/$split"
done
for split in $splits; do echo "$nl/$split.jsonl"; done | xargs "$py" -m evaluation.fields --data > "$out/readers/fields.txt"
for split in test heldout; do
    "$py" -m evaluation.noise --data "$data/$split.jsonl" --output "$out/noise/$split" > "$out/noise/$split.md"
done
summary() { "$py" -m evaluation.summary "$out" > experiments/nl/results.md; }
if [ "$stage" = cpu ]; then summary; exit 0; fi

# Gate R1: does a prompted reader already match the structure oracle on unseen wording?
decisive="$nl/test-unseen.jsonl $nl/test-discourse-unseen.jsonl $nl/heldout-unseen.jsonl $nl/heldout-discourse-unseen.jsonl"
for model in Qwen/Qwen3-1.7B Qwen/Qwen3-8B; do
    for shots in 0 4; do
        # shellcheck disable=SC2086
        "$py" -m baselines.llm_reader --data $decisive --model "$model" --shots "$shots" \
            --shots-from "$nl/train-discourse.jsonl" --output "$out/llm-${model#Qwen/}-$shots"
    done
done
summary

done_() { [ -f "$1/metrics.json" ]; }
sft="$py -m sook.paired_sft"
for split in $splits; do
    done_ "$out/base-$split/base" || $sft evaluate --data "$nl/$split.jsonl" --output "$out/base-$split"
done
for seed in 911 1 2; do
    done_ "$out/sft-$seed/adapted" || $sft train --seed "$seed" --epochs 3 --train "$nl/train-discourse.jsonl" \
        --data "$nl/dev-discourse.jsonl" --output "$out/sft-$seed"
    for split in $splits; do
        done_ "$out/sft-$seed-$split/adapted" || $sft evaluate --data "$nl/$split.jsonl" \
            --adapter "$out/sft-$seed/adapter" --output "$out/sft-$seed-$split"
    done
done
summary
# Family-level comparisons on the hardest split, by query and by whole E2/E4/matched-world units.
{
for unit in query switch pair contrast; do
    for reader in llm-Qwen3-8B-4 llm-Qwen3-1.7B-4; do
        "$py" -m evaluation.compare --unit "$unit" \
            --a "$out/$reader/test-discourse-unseen/predictions.jsonl:llm_reader" \
            --b "$out/readers/test-discourse-unseen/predictions.jsonl:nl_generic"
    done
    "$py" -m evaluation.compare --unit "$unit" \
        --a "$out/sft-911-test-discourse-unseen/adapted/predictions.jsonl:paired_sft" \
        --b "$out/readers/test-discourse-unseen/predictions.jsonl:nl_generic"
done
} >> experiments/nl/results.md

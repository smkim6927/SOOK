#!/bin/sh
# G3: the five interaction modules at one parameter budget, several seeds (paired comparisons).
#   sh experiments/ctd/g3_budget.sh                       # budget 262144, seeds 911 777 42, 12 epochs
#   BUDGETS="262144 1048576" sh experiments/ctd/g3_budget.sh
# Every kind is sized to about BUDGET interaction parameters (src/sook/ctd/interactions.py), so a gap
# between kinds is not a gap in size. Finished runs are skipped (resumable). Results:
#   experiments/ctd/g3-<host>.md       per run and mean +- sd over seeds
#   <run>/compare-<kind>.json          higher_order vs each kind, paired by family (Holm across splits)
set -eu
cd "$(dirname "$0")/../.."
py=${PYTHON:-./.venv-bench/bin/python}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=${WANDB_PROJECT:-SOOK} WANDB_CONSOLE=${WANDB_CONSOLE:-off}
out=${RUN_DIR:-experiments/runs}/ctd-g3
seeds=${SEEDS:-911 777 42}
budgets=${BUDGETS:-262144}
kinds="unary bilinear mlp attention higher_order"
cfg=experiments/ctd/configs/base.json
common="epochs=${EPOCHS:-12} limit=${LIMIT:-0}"
"$py" scripts/validate_jtd.py --data data/processed/jtd-v2 --no-degree >/dev/null || { echo "SOOK-JTD v2 fails validation"; exit 1; }
for budget in $budgets; do
    for seed in $seeds; do
        for kind in $kinds; do
            # shellcheck disable=SC2086
            "$py" -m sook.ctd.train --config "$cfg" --output "$out" --set $common seed="$seed" \
                interaction="\"$kind\"" interaction_budget="$budget"
        done
        # shellcheck disable=SC2086
        a="$out/$("$py" -m sook.ctd.train --config "$cfg" --print-run-id --set $common seed="$seed" \
            interaction='"higher_order"' interaction_budget="$budget")"
        for kind in unary bilinear mlp attention; do
            # shellcheck disable=SC2086
            b="$out/$("$py" -m sook.ctd.train --config "$cfg" --print-run-id --set $common seed="$seed" \
                interaction="\"$kind\"" interaction_budget="$budget")"
            "$py" -m sook.ctd.evaluate compare "$a" "$b" > "$a/compare-$kind.json"
        done
    done
done
host=$(hostname -s)
{ "$py" -m sook.ctd.report "$out"; echo; "$py" -m sook.ctd.report "$out" --aggregate; } > "experiments/ctd/g3-$host.md"
echo "wrote experiments/ctd/g3-$host.md"

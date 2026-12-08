#!/bin/sh
# CTD diagnostics and main runs on one A100, in the order the plan requires. Each stage is opt-in
# (STAGES=...), so nothing expensive starts by accident; finished runs are skipped (resumable).
#   STAGES="diagnostics" sh experiments/ctd/run_gpu.sh
#   STAGES="proposed" SEEDS="911 777 42" sh experiments/ctd/run_gpu.sh
#   STAGES="probe" RUN=experiments/runs/ctd/<run id> sh experiments/ctd/run_gpu.sh
# Stages
#   diagnostics  frozen encoder, independent (unary), pairwise (bilinear), parameter-matched MLP, set
#                attention, and the representation baselines (contrastive, contrastive + roles,
#                TPOUR-style), seed 911; LLM direct answers and extract-then-execute on every test
#                split (LLM_LIMIT cases each). Read these before training the proposed model: if the
#                independent and set-based models do not fail on the diagnostic splits, stop and
#                revisit the benchmark rather than proceeding.
#   proposed     the higher-order model (and with the SOOK set preference) for every seed in SEEDS,
#                plus the diagnostics' interaction modules for the same seeds (paired comparisons)
#   compare      paired family-level comparisons (Holm across splits): higher_order vs each baseline
#   probe        latent analysis of RUN on test_iid and test_ood_arity
# Calibration is fitted inside each run on the calibration split after the reasoner is frozen.
set -eu
cd "$(dirname "$0")/../.."
py=${PYTHON:-./.venv-bench/bin/python}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=${WANDB_PROJECT:-SOOK} WANDB_CONSOLE=${WANDB_CONSOLE:-off}
out=${RUN_DIR:-experiments/runs}/ctd
stages=${STAGES:?set STAGES (diagnostics, proposed, compare, probe)}
seeds=${SEEDS:-911}
cfg=experiments/ctd/configs/base.json
train() { "$py" -m sook.ctd.train --config "$cfg" --output "$out" --set "$@"; }
rid() { "$py" -m sook.ctd.train --config "$cfg" --print-run-id --set "$@"; }   # the run folder name, no globbing
"$py" scripts/validate_jtd.py --data data/processed/jtd-v2 --no-degree >/dev/null || { echo "SOOK-JTD v2 fails validation"; exit 1; }
for stage in $stages; do
    case $stage in
    diagnostics)
        train representation='"frozen"' interaction='"unary"'
        for kind in unary bilinear mlp attention; do train interaction="\"$kind\""; done
        for rep in contrastive contrastive_role tpour; do train representation="\"$rep\"" pretrain_epochs=2; done
        "$py" -m evaluation.jtd_llm --data data/processed/jtd-v2 --modes direct extract --limit "${LLM_LIMIT:-300}" \
            --splits test_iid test_ood_ops test_ood_depth test_ood_roles test_ood_time test_ood_arity \
            --model "${MODEL:-Qwen/Qwen3-8B}" --output "${RUN_DIR:-experiments/runs}/jtd-llm/$(basename "${MODEL:-Qwen3-8B}")"
        ;;
    proposed)
        for seed in $seeds; do
            train seed="$seed"
            train seed="$seed" set_preference=0.5
            for kind in unary bilinear mlp attention; do train seed="$seed" interaction="\"$kind\""; done
        done
        ;;
    compare)
        for seed in $seeds; do
            a="$out/$(rid seed="$seed")"
            for kind in unary bilinear mlp attention; do
                b="$out/$(rid seed="$seed" interaction="\"$kind\"")"
                "$py" -m sook.ctd.evaluate compare "$a" "$b" > "$a/compare-$kind.json"
            done
        done
        ;;
    probe)
        for split in test_iid test_ood_arity; do "$py" -m sook.ctd.probe "${RUN:?set RUN}" --split "$split"; done
        ;;
    *) echo "unknown stage $stage"; exit 1 ;;
    esac
done
"$py" -m sook.ctd.report "$out" > "experiments/ctd/results-$(hostname -s).md"

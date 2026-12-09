#!/bin/sh
# The 12/9 priorities on one A100, in order; each stage is skipped when its result file exists.
#   sh experiments/ctd/run_1209.sh                          # every stage
#   STAGES="errors probe" sh experiments/ctd/run_1209.sh    # some stages
# Stages (results in experiments/ctd/, logs in experiments/runs/1209-<stage>.log)
#   errors       P1: clause transcription errors of the archived LLM smoke run (CPU, seconds)
#   llm          P1: extract, guided and staged (+ retry) with Qwen3-8B on test_iid and the five OOD splits
#                (reuses the smoke replies read-only; 1-2 h)
#   g3           P2: the five interaction kinds at 262144 parameters, seeds 911 777 42 (2-3 h)
#   probe        P3: date probes of the frozen embedder (G2; minutes)
#   recalibrate  P4: per-target calibrators for the archived full-budget runs, OOD ECE table (minutes)
set -eu
cd "$(dirname "$0")/../.."
py=${PYTHON:-./.venv-bench/bin/python}
[ -x "$py" ] || py=$(command -v "$py") || { echo "no python at $py: set PYTHON"; exit 1; }
export PYTHON="$py" PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=${WANDB_PROJECT:-SOOK} WANDB_CONSOLE=${WANDB_CONSOLE:-off}
runs=${RUN_DIR:-experiments/runs}
data=data/processed/jtd-v2
splits="test_iid test_ood_ops test_ood_depth test_ood_roles test_ood_time test_ood_arity"
host=$(hostname -s)
mkdir -p "$runs"
for stage in ${STAGES:-errors llm g3 probe recalibrate}; do
    log="$runs/1209-$stage.log"
    case $stage in
    errors)
        out=experiments/ctd/llm-errors-smoke.md
        [ -s "$out" ] || "$py" -m evaluation.jtd_errors "$runs/jtd-llm-smoke" --data "$data" --conditions extract > "$out"
        ;;
    llm)
        out=experiments/ctd/llm-errors-p1.md
        if [ ! -s "$out" ]; then
            "$py" -c "import vllm" 2>/dev/null || { echo "$py has no vllm: set PYTHON to the venv that ran the 12/8 smoke"; exit 1; }
            # shellcheck disable=SC2086
            if ! "$py" -m evaluation.jtd_llm --data "$data" --splits $splits --modes extract guided staged \
                --model "${MODEL:-Qwen/Qwen3-8B}" --reuse "$runs/jtd-llm-smoke" --output "$runs/jtd-llm-p1" > "$log" 2>&1; then
                echo "llm stage failed; last lines of $log:"; tail -20 "$log"; exit 1
            fi
            "$py" -m evaluation.jtd_errors "$runs/jtd-llm-p1" --data "$data" > "$out"
        fi
        ;;
    g3)
        out=experiments/ctd/g3-$host.md
        if [ ! -s "$out" ] && ! RUN_DIR="$runs" sh experiments/ctd/g3_budget.sh > "$log" 2>&1; then
            echo "g3 stage failed; last lines of $log:"; tail -20 "$log"; exit 1
        fi
        ;;
    probe)
        out=experiments/ctd/probe-time/probe-time.md
        [ -s "$out" ] || "$py" -m sook.ctd.probe_time --config experiments/ctd/configs/base.json \
            --out experiments/ctd/probe-time 2>&1 | tee "$log"
        ;;
    recalibrate)
        out=experiments/ctd/calibration-1209-$host.md
        if [ ! -s "$out" ]; then
            for run in "$runs"/ctd-gpu-smoke/ctd-structured-*; do
                [ -f "$run/checkpoints/best.pt" ] && "$py" -m sook.ctd.evaluate run "$run" --recalibrate 2>&1 | tee -a "$log"
            done
            "$py" -m sook.ctd.report "$runs/ctd-gpu-smoke" --eval eval-structured > "$out"
        fi
        ;;
    *) echo "unknown stage $stage"; exit 1 ;;
    esac
    echo "== $stage done: $out"
done

#!/bin/sh
# Public-benchmark QA on one A100 40GB (see experiments/benchmarks.md). Finished steps are skipped.
# Run it inside tmux; every stage shows a progress bar with the time left for that stage.
#   sh experiments/benchmarks/run.sh 2>&1 | tee experiments/benchmarks/run-Qwen3-8B.log
#   MODEL=Qwen/Qwen3-1.7B DATASETS="memconflict atoke" EXTRA="--max-cases 10" sh experiments/benchmarks/run.sh
#   BUDGET=6000 sh experiments/benchmarks/run.sh     # equal prompt budget for every method (separate run folder)
# Scoring writes <run>-scored/ (dataset rules + pinned BEM answer-equivalence classifier; EQUIVALENCE=none
# leaves undecided answers undecided). JUDGE=<model> adds auxiliary LLM verdicts in their own folder.
# W&B (project SOOK, group bench-<model>) gets aggregates only: scores, timings, GPU use. Turn it
# off with WANDB_MODE=disabled. Console capture is off so that no benchmark text is uploaded.
# Writes experiments/benchmarks/results-<model>.md (aggregates only; safe to commit) and
# experiments/benchmarks/bench-<model>.tar.gz (predictions with benchmark text: share it in the
# chat, do not commit it to the public repository).
set -eu
cd "$(dirname "$0")/../.."
py=${PYTHON:-./.venv-bench/bin/python}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
datasets=${DATASETS:-"memconflict longmemeval memoryagentbench minteval atoke"}
model=${MODEL:-Qwen/Qwen3-8B}
judge=${JUDGE:-}
tag=$(basename "$model")
if [ -n "${BUDGET:-}" ]; then
    EXTRA="${EXTRA:-} --budget $BUDGET"
    tag="$tag-budget$BUDGET"
fi
out=${RUN_DIR:-experiments/runs}/bench/$tag
log=experiments/benchmarks/errors-$tag.txt
mkdir -p "$out"
: > "$log"
started=$(date +%s)
n=0
total=$(( $(echo $datasets | wc -w) * 2 + 3 + $([ -n "$judge" ] && echo 1 || echo 0) ))
step() {
    n=$((n + 1))
    echo "== [$n/$total] $(date +%H:%M), $(( ($(date +%s) - started) / 60 )) min so far: $*"
}
export WANDB_PROJECT=${WANDB_PROJECT:-SOOK} WANDB_CONSOLE=${WANDB_CONSOLE:-off}
if [ "${WANDB_MODE:-online}" = online ]; then
    # Fail now rather than hours later: wandb installed and logged in (or WANDB_API_KEY set).
    if ! check=$("$py" -c "import wandb; wandb.login(verify=True)" 2>&1 </dev/null); then  # never prompt
        echo "$check" | tail -3
        echo "W&B is not ready: $py -m pip install wandb && $(dirname "$py")/wandb login"
        echo "(or run without it: WANDB_MODE=disabled sh experiments/benchmarks/run.sh)"
        exit 1
    fi
fi
# Stop early when the GPU stack is broken instead of failing once per dataset.
"$py" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else
'torch %s (CUDA %s) sees no GPU: run sh experiments/benchmarks/setup_env.sh' % (torch.__version__, torch.version.cuda))"
step "fetch $datasets"
# shellcheck disable=SC2086
"$py" scripts/fetch_external.py --datasets $datasets
for dataset in $datasets; do
    step "$dataset: dense retrieval scores"
    # One process per dataset and step: a loader that fails on an unseen schema does not stop the
    # others, and the embedder (retrieve, for rag_dense) leaves the GPU before the answer model loads.
    # shellcheck disable=SC2086
    "$py" -m evaluation.bench_qa retrieve --dataset "$dataset" --model "$model" --output "$out" ${EXTRA:-} \
        || echo "== $dataset: retrieve failed (rag_dense skipped)" >> "$log"
    step "$dataset: answers"
    # shellcheck disable=SC2086
    if ! "$py" -m evaluation.bench_qa answer --dataset "$dataset" --model "$model" --output "$out" ${EXTRA:-}; then
        { echo "== $dataset failed; first raw rows:"; "$py" -m evaluation.bench_qa inspect --dataset "$dataset"; } >> "$log" 2>&1 || true
    fi
done
step "scoring (rules + pinned BEM equivalence; predictions are not modified)"
scored="$out-scored"
"$py" -m evaluation.bench_qa score --runs "$out" --output "$scored" --equivalence "${EQUIVALENCE:-bem}"
if [ -n "$judge" ]; then
    step "auxiliary judge $judge"
    "$py" -m evaluation.bench_qa judge --runs "$out" --model "$judge" --max-model-len 8192
fi
step "summary"
"$py" -m evaluation.bench_qa summary --runs "$scored" > "experiments/benchmarks/results-$tag.md"
cat "$log" >> "experiments/benchmarks/results-$tag.md"
(cd "$out/.." && find "$tag" "$tag-scored" -name predictions.jsonl -o -name scores.jsonl -o -name 'metrics*.json' \
    -o -name config.json -o -name settings.json -o -name scorer_config.json | \
    tar czf "$OLDPWD/experiments/benchmarks/bench-$tag.tar.gz" -T -)
echo "done in $(( ($(date +%s) - started) / 60 )) min: experiments/benchmarks/results-$tag.md, experiments/benchmarks/bench-$tag.tar.gz"

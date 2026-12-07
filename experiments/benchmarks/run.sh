#!/bin/sh
# Public-benchmark QA on one A100 40GB (see experiments/benchmarks.md). Finished steps are skipped.
#   sh experiments/benchmarks/run.sh
#   MODEL=Qwen/Qwen3-1.7B DATASETS="memconflict atoke" EXTRA="--max-cases 10" sh experiments/benchmarks/run.sh
# Writes experiments/benchmarks/results-<model>.md (aggregates only; safe to commit) and
# experiments/benchmarks/bench-<model>.tar.gz (predictions with benchmark text: share it in the
# chat, do not commit it to the public repository).
set -eu
cd "$(dirname "$0")/../.."
py=${PYTHON:-./.venv-bench/bin/python}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
datasets=${DATASETS:-"memconflict longmemeval memoryagentbench minteval atoke"}
model=${MODEL:-Qwen/Qwen3-8B}
judge=${JUDGE:-Qwen/Qwen3-8B}
tag=$(basename "$model")
out=${RUN_DIR:-experiments/runs}/bench/$tag
log=experiments/benchmarks/errors-$tag.txt
mkdir -p "$out"
: > "$log"
# Stop early when the GPU stack is broken instead of failing once per dataset.
"$py" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else
'torch %s (CUDA %s) sees no GPU: run sh experiments/benchmarks/setup_env.sh' % (torch.__version__, torch.version.cuda))"
# shellcheck disable=SC2086
"$py" scripts/fetch_external.py --datasets $datasets
for dataset in $datasets; do
    # One process per dataset and step: a loader that fails on an unseen schema does not stop the
    # others, and the embedder (retrieve, for rag_dense) leaves the GPU before the answer model loads.
    # shellcheck disable=SC2086
    "$py" -m evaluation.bench_qa retrieve --dataset "$dataset" --model "$model" --output "$out" ${EXTRA:-} \
        || echo "== $dataset: retrieve failed (rag_dense skipped)" >> "$log"
    # shellcheck disable=SC2086
    if ! "$py" -m evaluation.bench_qa answer --dataset "$dataset" --model "$model" --output "$out" ${EXTRA:-}; then
        { echo "== $dataset failed; first raw rows:"; "$py" -m evaluation.bench_qa inspect --dataset "$dataset"; } >> "$log" 2>&1 || true
    fi
done
"$py" -m evaluation.bench_qa judge --runs "$out" --model "$judge" --max-model-len 8192
"$py" -m evaluation.bench_qa summary --runs "$out" > "experiments/benchmarks/results-$tag.md"
cat "$log" >> "experiments/benchmarks/results-$tag.md"
(cd "$out/.." && find "$tag" -name predictions.jsonl -o -name metrics.json -o -name config.json | \
    tar czf "$OLDPWD/experiments/benchmarks/bench-$tag.tar.gz" -T -)
echo "done: experiments/benchmarks/results-$tag.md, experiments/benchmarks/bench-$tag.tar.gz"

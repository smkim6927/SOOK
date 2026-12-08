#!/bin/sh
# GPU smoke test of the CTD pipeline on one A100 (about 1 hour). Run it inside tmux:
#   sh experiments/ctd/smoke_gpu.sh 2>&1 | tee experiments/ctd/smoke-gpu.log
# Gate 0: SOOK-JTD v2 is built and passes the independent validation (scripts/validate_jtd.py), and
#         the leakage audit (sook.ctd.audit) finds no input that hidden or gold-only records change.
# Gate 1: every interaction module and representation baseline trains on the full training split for
#         EPOCHS (default 12) epochs with the frozen Qwen3-Embedding-0.6B encoder: the same budget as
#         the CPU smoke (2,400 cases x 12 epochs = 1,800 steps). The 12/8 run used 200 cases x 2 epochs
#         (26 steps); a hash encoder at that budget gives the same numbers, so they measured the budget.
# Gate 2: an LLM (MODEL, default Qwen/Qwen3-8B) transcribes 40 cases of two test splits; direct answers
#         and extract-then-execute are scored (with the oracle-anchor and oracle-clause conditions), and
#         the higher-order model is evaluated on the transcribed structure (nl_extracted track) and on
#         the same cases' structured view.
# Interaction modules are not parameter matched across kinds (attention is ~100x the higher-order
# module at latent 256): the report lists parameters; matched-budget comparisons belong to gate G3.
# Nothing here is a paper result. Full runs: experiments/ctd/run_gpu.sh (not started automatically).
# W&B: project SOOK, groups ctd (training) and jtd-<model> (LLM); WANDB_MODE=disabled turns it off.
# Aggregates (no benchmark text): experiments/ctd/smoke-gpu-<host>.md. To send results back:
#   tar czf ctd-gpu-smoke.tar.gz experiments/ctd/smoke-gpu-*.md experiments/runs/ctd-gpu-smoke/*/{config,provenance,summary}.json \
#       experiments/runs/ctd-gpu-smoke/*/eval*/*/metrics.json experiments/runs/jtd-llm-smoke
set -eu
cd "$(dirname "$0")/../.."
py=${PYTHON:-./.venv-bench/bin/python}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=${WANDB_PROJECT:-SOOK} WANDB_CONSOLE=${WANDB_CONSOLE:-off}
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}  # deterministic cuBLAS
out=${RUN_DIR:-experiments/runs}/ctd-gpu-smoke
llm=${RUN_DIR:-experiments/runs}/jtd-llm-smoke
model=${MODEL:-Qwen/Qwen3-8B}
"$py" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 'no GPU visible to torch')"
# .venv-bench (experiments/benchmarks/setup_env.sh) already has these; do not reinstall torch or
# transformers there (vLLM pins them)
"$py" -c "import numpy, transformers, tqdm, vllm" || { echo "missing packages in $py: run experiments/benchmarks/setup_env.sh"; exit 1; }
if [ "${WANDB_MODE:-online}" = online ]; then
    # fail now rather than hang at the first run: wandb installed and logged in (or WANDB_API_KEY set)
    "$py" -c "import wandb; wandb.login(verify=True)" </dev/null >/dev/null 2>&1 \
        || { echo "W&B is not ready: $(dirname "$py")/wandb login  (or WANDB_MODE=disabled sh $0)"; exit 1; }
fi

echo "== gate 0: SOOK-JTD v2 and the leakage audit"
[ -s data/processed/jtd-v2/manifest.json ] || "$py" scripts/build_jtd.py --release 2
"$py" scripts/validate_jtd.py --data data/processed/jtd-v2 || { echo "validation failed: stop"; exit 1; }
"$py" -m sook.ctd.audit --data data/processed/jtd-v2 --limit 300 > experiments/ctd/leakage-audit-gpu.md
awk -F'|' '$4 ~ /[0-9]/ && $4+0 > 0 {bad=1} END {exit bad}' experiments/ctd/leakage-audit-gpu.md \
    || { echo "leakage audit: an input changed (experiments/ctd/leakage-audit-gpu.md): stop"; exit 1; }

budget="limit=${LIMIT:-0} epochs=${EPOCHS:-12} checkpoint_every=200"
cfg=experiments/ctd/configs/base.json
echo "== gate 1: interaction modules and representations ($budget)"
for kind in unary bilinear mlp attention higher_order; do
    "$py" -m sook.ctd.train --config "$cfg" --output "$out" --set $budget interaction="\"$kind\""
done
"$py" -m sook.ctd.train --config "$cfg" --output "$out" --set $budget representation='"frozen"'
for rep in contrastive contrastive_role tpour; do
    "$py" -m sook.ctd.train --config "$cfg" --output "$out" --set $budget representation="\"$rep\"" pretrain_epochs=1
done

echo "== gate 2: LLM direct answers and extract-then-execute (40 cases of test_iid and test_ood_arity)"
"$py" -m evaluation.jtd_llm --data data/processed/jtd-v2 --splits test_iid test_ood_arity --modes direct extract \
    --limit 40 --model "$model" --output "$llm"
best="$out/$("$py" -m sook.ctd.train --config "$cfg" --print-run-id --set $budget interaction='"higher_order"')"
for track in structured nl_extracted; do  # the same transcribed cases on both tracks
    "$py" -m sook.ctd.evaluate run "$best" --track "$track" --transcriptions "$llm" --splits test_iid test_ood_arity
done

"$py" -m sook.ctd.report "$out" > "experiments/ctd/smoke-gpu-$(hostname -s).md"
for cond in direct extract extract_oracle_anchor extract_oracle_clause; do
    for split in test_iid test_ood_arity; do
        "$py" -c "import json,sys; m=json.load(open(sys.argv[1])); print(sys.argv[2], sys.argv[3], 'joint', round(m['joint']['rate'],3), 'unparsed', m['unparsed'], 'schema', m['schema_errors'], 'execute', m['execute_errors'])" \
            "$llm/$cond/$split/metrics.json" "$cond" "$split" >> "experiments/ctd/smoke-gpu-$(hostname -s).md" || true
    done
done
echo "== done: experiments/ctd/smoke-gpu-$(hostname -s).md"

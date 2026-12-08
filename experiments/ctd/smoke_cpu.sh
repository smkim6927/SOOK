#!/bin/sh
# CPU smoke diagnostics for the CTD package (no GPU, no download): the hash text encoder stands in
# for Qwen3-Embedding, so these numbers check that the pipeline trains and evaluates end to end and
# how the interaction modules compare on the same inputs; they are not paper results.
#   sh experiments/ctd/smoke_cpu.sh            # SOOK-JTD v2 at data/processed/jtd-v2 (build it first)
#   EPOCHS=4 RUNS="unary higher_order" sh experiments/ctd/smoke_cpu.sh
# Each run: experiments/runs/ctd-cpu-smoke/<run id>/ (config, provenance, checkpoints, eval, summary).
# Aggregates: experiments/ctd/smoke-cpu.md (python -m sook.ctd.report).
set -eu
cd "$(dirname "$0")/../.."
py=${PYTHON:-python}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}" WANDB_MODE=${WANDB_MODE:-disabled}
epochs=${EPOCHS:-12}
out=${RUN_DIR:-experiments/runs}/ctd-cpu-smoke
common="limit=0 batch_size=16 latent=64 rank=16 max_order=4 encoder_dim=256 checkpoint_every=500 num_threads=2 epochs=$epochs"
runs=${RUNS:-"unary bilinear mlp attention higher_order frozen contrastive contrastive_role tpour set_preference"}
for name in $runs; do
    case $name in
    unary|bilinear|mlp|attention|higher_order) extra="interaction=\"$name\" representation=\"full\"" ;;
    frozen) extra="interaction=\"higher_order\" representation=\"frozen\"" ;;
    contrastive|contrastive_role|tpour) extra="interaction=\"higher_order\" representation=\"$name\" pretrain_epochs=2" ;;
    set_preference) extra="interaction=\"higher_order\" representation=\"full\" set_preference=0.5" ;;
    *) echo "unknown run $name"; exit 1 ;;
    esac
    echo "== $(date +%H:%M) $name"
    # shellcheck disable=SC2086
    eval "\"$py\" -m sook.ctd.train --smoke --output \"$out\" --set $common $extra" 2>&1 | grep -v "it/s\]\|s/it\]\|/s, loss\|text/s\]" || echo "== $name failed"
done
"$py" -m sook.ctd.report "$out" > experiments/ctd/smoke-cpu.md
echo "aggregates: experiments/ctd/smoke-cpu.md"

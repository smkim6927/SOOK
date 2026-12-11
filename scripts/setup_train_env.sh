#!/bin/sh
# Build the training environment (.venv-lm) on top of .venv-bench.
#
# .venv-bench already runs Qwen3-8B on this GPU through vLLM, so its torch build matches the driver.
# .venv-lm reuses that torch and transformers (no new torch download) and adds only peft and
# accelerate in its own site-packages. .venv-bench itself is not changed.
#
# Why: `pip install -e ".[sft,tracking]"` into a fresh venv pulls the newest torch from PyPI
# (2.15, CUDA 13.2). On the A100 server that torch failed at `import torch._dynamo` (12/11), and a
# CUDA 13 build also needs a 580+ driver.
#
#   sh scripts/setup_train_env.sh          # moves an existing .venv-lm aside, builds a new one, checks it
set -eu
cd "$(dirname "$0")/.."
BENCH=${BENCH:-.venv-bench}
OUT=${OUT:-.venv-lm}
PEFT=${PEFT:-0.22.0}
ACCELERATE=${ACCELERATE:-1.16.0}

[ -x "$BENCH/bin/python" ] || { echo "no $BENCH/bin/python (set BENCH)"; exit 1; }
if [ -e "$OUT" ]; then
    old="$OUT.old-$(date +%m%d%H%M)"
    mv "$OUT" "$old"
    echo "moved the existing $OUT to $old (delete it yourself once the new one works)"
fi

# same interpreter as the bench env; pip comes from the bench env, so ensurepip is not needed
"$BENCH/bin/python" -m venv --without-pip "$OUT"
bench_site=$("$BENCH/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
own_site=$("$OUT/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
# own site-packages first, then the bench env (addsitedir also runs the bench env's .pth files)
echo "import site; site.addsitedir('$bench_site')" > "$own_site/zz_bench.pth"
"$BENCH/bin/python" -m pip install --quiet --no-deps --target "$own_site" "peft==$PEFT" "accelerate==$ACCELERATE"

"$OUT/bin/python" - <<'EOF'
import torch, torch._dynamo, transformers, peft, accelerate
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}, GPU {torch.cuda.is_available()}), "
      f"transformers {transformers.__version__}, peft {peft.__version__}, accelerate {accelerate.__version__}")
print(f"torch from {torch.__file__}")
EOF
echo "ok: $OUT is ready (PY_TRAIN default in experiments/lm/run.sh)"

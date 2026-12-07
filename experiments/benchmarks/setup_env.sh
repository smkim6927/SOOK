#!/bin/sh
# Builds .venv-bench for the benchmark runs: a released CPython (the image's python is
# 3.11.0rc1, which breaks torch.compile) and a vLLM built for CUDA 12.x. Driver 575 runs CUDA
# up to 12.9, while the PyPI vLLM wheel links CUDA 13 (libcudart.so.13), so the wheel comes from
# the vLLM GitHub release (+cu129, else +cu128) with torch from the matching PyTorch index.
# Every step is tried in turn; if no vLLM installs, transformers is installed instead (slower).
# No root needed. Everything is also written to experiments/benchmarks/setup-log.txt.
#   VLLM_VERSIONS="0.34.0 0.33.0" sh experiments/benchmarks/setup_env.sh   (versions to try, newest first)
set -u
cd "$(dirname "$0")/../.."
venv=${VENV:-.venv-bench}
log=experiments/benchmarks/setup-log.txt

main() {
    python3 -m pip install --user --quiet --upgrade uv || { echo "FAILED: pip install uv"; return 1; }
    uv="$(python3 -m site --user-base)/bin/uv"
    echo "uv: $("$uv" --version)"
    [ -f "$venv/pyvenv.cfg" ] && rm -rf "$venv"  # start clean
    UV_PYTHON_PREFERENCE=only-managed "$uv" venv --python 3.11 --seed "$venv" || { echo "FAILED: uv venv"; return 1; }
    py="$venv/bin/python"
    installed=""
    for version in ${VLLM_VERSIONS:-0.34.0 0.33.1 0.33.0 0.32.1 0.32.0 0.31.0}; do
        for cuda in 129 128; do
            url="https://github.com/vllm-project/vllm/releases/download/v$version/vllm-$version+cu$cuda-cp38-abi3-manylinux_2_28_x86_64.whl"
            # GET one byte: release assets redirect to signed URLs that may refuse HEAD.
            curl -sfL -r 0-0 -o /dev/null -m 60 "$url" || continue
            echo "found $url"
            if "$uv" pip install --python "$py" "$url" --torch-backend="cu$cuda"; then installed=$url
            elif "$uv" pip install --python "$py" "$url" --extra-index-url "https://download.pytorch.org/whl/cu$cuda" \
                    --index-strategy unsafe-best-match; then installed=$url
            else echo "FAILED to install $url"; fi
            [ -n "$installed" ] && break 2
        done
    done
    if [ -n "$installed" ]; then
        "$venv/bin/vllm" download-kernels >/dev/null 2>&1 || true  # newer releases fetch some kernels separately
    else
        echo "no CUDA 12 vLLM installed; installing transformers only (slower backend)"
        "$uv" pip install --python "$py" torch transformers --torch-backend=cu126 || echo "FAILED: torch/transformers"
    fi
    "$uv" pip install --python "$py" rank-bm25==0.2.2 pyarrow==22.0.0 ijson==3.4.0.post0 tqdm huggingface_hub "wandb>=0.19,<1" "datasets>=3,<5" \
        || echo "FAILED: data packages"
    "$py" - <<'PY'
import sys
try:
    import torch
    print("python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA build", torch.version.cuda,
          "| GPU visible", torch.cuda.is_available())
except Exception as exc:
    print("torch unavailable:", type(exc).__name__, exc)
try:
    import vllm
    from vllm import LLM  # noqa: F401
    print("vllm", vllm.__version__, "| import ok")
except Exception as exc:
    print("vllm unavailable:", type(exc).__name__, exc, "| runs will use transformers")
PY
    echo "next: SERVE=1 PYTHON=$venv/bin/python sh experiments/benchmarks/check_env.sh"
}

main 2>&1 | tee "$log"

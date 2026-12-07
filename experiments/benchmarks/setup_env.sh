#!/bin/sh
# Builds .venv-bench for the benchmark runs: a released CPython (the image's python is
# 3.11.0rc1, which breaks torch.compile) and a vLLM built for CUDA 12.x. Driver 575 runs CUDA
# up to 12.9, while the PyPI vLLM wheel links CUDA 13 (libcudart.so.13), so the wheel comes from
# the vLLM GitHub release (+cu129, else +cu128) with torch from the matching PyTorch index.
# No root needed. Prints what it got.
#   VLLM_VERSIONS="0.34.0 0.33.0" sh experiments/benchmarks/setup_env.sh   (versions to try, newest first)
set -eu
cd "$(dirname "$0")/../.."
venv=${VENV:-.venv-bench}
python3 -m pip install --user --quiet --upgrade uv
uv="$(python3 -m site --user-base)/bin/uv"
if [ -f "$venv/pyvenv.cfg" ]; then rm -rf "$venv"; fi  # start clean: the old one holds a CUDA 13 vLLM
UV_PYTHON_PREFERENCE=only-managed "$uv" venv --python 3.11 --seed "$venv"
url=""
for version in ${VLLM_VERSIONS:-0.34.0 0.33.1 0.33.0 0.32.1 0.32.0 0.31.0}; do
    for cuda in 129 128; do
        candidate="https://github.com/vllm-project/vllm/releases/download/v$version/vllm-$version+cu$cuda-cp38-abi3-manylinux_2_28_x86_64.whl"
        if curl -sfIL -o /dev/null -m 30 "$candidate"; then url=$candidate; break 2; fi
    done
done
if [ -n "$url" ]; then
    echo "installing $url"
    "$uv" pip install --python "$venv/bin/python" "$url" --extra-index-url "https://download.pytorch.org/whl/cu$cuda"
    "$venv/bin/vllm" download-kernels 2>/dev/null || true  # newer releases fetch some kernels separately
else
    echo "no CUDA 12 vLLM wheel found; installing transformers only (slower backend)"
    "$uv" pip install --python "$venv/bin/python" torch transformers --torch-backend=cu126
fi
"$uv" pip install --python "$venv/bin/python" rank-bm25==0.2.2 pyarrow==22.0.0 ijson==3.4.0.post0 tqdm
"$venv/bin/python" - <<'PY'
import sys
import torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA build", torch.version.cuda,
      "| GPU visible", torch.cuda.is_available())
try:
    import vllm
    from vllm import LLM  # noqa: F401
    print("vllm", vllm.__version__, "| import ok")
except Exception as exc:
    print("vllm unavailable:", type(exc).__name__, exc, "| runs will use transformers")
PY
echo "next: SERVE=1 PYTHON=$venv/bin/python sh experiments/benchmarks/check_env.sh"

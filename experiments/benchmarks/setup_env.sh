#!/bin/sh
# Builds .venv-bench for the benchmark runs: a released CPython (the image's python is
# 3.11.0rc1, which breaks torch.compile) and vLLM with a torch CUDA build this driver supports
# (uv's --torch-backend=auto reads the driver). No root needed. Prints what it got.
set -eu
cd "$(dirname "$0")/../.."
venv=${VENV:-.venv-bench}
python3 -m pip install --user --quiet --upgrade uv
uv="$(python3 -m site --user-base)/bin/uv"
UV_PYTHON_PREFERENCE=only-managed "$uv" venv --python 3.11 --seed --allow-existing "$venv"
"$uv" pip install --python "$venv/bin/python" vllm --torch-backend=auto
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
    print("vllm import failed:", type(exc).__name__, exc)
PY
echo "next: PYTHON=$venv/bin/python SERVE=1 sh experiments/benchmarks/check_env.sh"

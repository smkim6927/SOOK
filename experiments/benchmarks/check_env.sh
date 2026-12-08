#!/bin/sh
# Can this machine run the competitor baselines (Mem0, Graphiti, TransMem)?
# Prints one OK/NO line per requirement and writes experiments/benchmarks/env-check.txt.
#   sh experiments/benchmarks/check_env.sh            (quick: nothing is installed or left running)
#   SERVE=1 sh experiments/benchmarks/check_env.sh    (also starts vLLM's OpenAI server for ~2 min)
set -u
cd "$(dirname "$0")/../.."
py=${PYTHON:-python3}
out=experiments/benchmarks/env-check.txt
: > "$out"
say() { echo "$1" | tee -a "$out"; }
has() { command -v "$1" >/dev/null 2>&1; }

say "== $(date -u +%FT%TZ) $(uname -srm)"
# 1. GPU
if has nvidia-smi; then
    say "OK  gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
else say "NO  gpu: nvidia-smi not found"; fi
# 2. Network to the hosts the baselines download from
for url in https://huggingface.co https://github.com https://pypi.org https://registry-1.docker.io/v2/; do
    code=$(curl -s -o /dev/null -m 10 -w '%{http_code}' "$url" || echo 000)
    case $code in 2*|3*|401) say "OK  net: $url ($code)";; *) say "NO  net: $url ($code)";; esac
done
# 3. Containers (Neo4j for Graphiti and TransMem)
if has docker && docker info >/dev/null 2>&1; then
    say "OK  docker: $(docker --version)"
    if docker run --rm --pull=missing neo4j:5 neo4j --version >/dev/null 2>&1; then
        say "OK  neo4j image: neo4j:5 runs"
    else say "NO  neo4j image: docker run neo4j:5 failed (pull blocked or no permission)"; fi
elif has docker; then say "NO  docker: installed but daemon not reachable (permission or not running)"
else say "NO  docker: not installed"; fi
has podman && say "OK  podman: $(podman --version) (alternative to docker)"
has apptainer && say "OK  apptainer: $(apptainer --version)"
has singularity && say "OK  singularity: $(singularity --version)"
# Neo4j without containers needs Java 17+
if has java; then say "OK  java: $(java -version 2>&1 | head -1)"; else say "NO  java: not installed (needed for Neo4j without docker)"; fi
has neo4j && say "OK  neo4j binary: $(neo4j --version 2>/dev/null)"
# 4. Python side
say "$("$py" -c 'import sys; print("OK  python:", sys.version.split()[0])' 2>&1)"
for mod in torch transformers vllm openai mem0 graphiti_core neo4j; do
    if "$py" -c "import $mod" >/dev/null 2>&1; then
        say "OK  python module: $mod $("$py" -c "import $mod; print(getattr($mod, '__version__', ''))" 2>/dev/null)"
    else say "NO  python module: $mod (pip install needed)"; fi
done
# Things that broke the first run: a release-candidate Python, and a torch CUDA build newer
# than the driver supports (driver 575 = CUDA 12.9; torch +cu130 needs driver 580+).
"$py" -c 'import sys; sys.exit(0 if sys.version_info.releaselevel == "final" else 1)' \
    && say "OK  python release: final" || say "NO  python release: $("$py" -V 2>&1) is a pre-release (torch.compile breaks)"
cuda=$("$py" -c 'import torch; print(torch.version.cuda, torch.cuda.is_available())' 2>/dev/null)
case $cuda in *True) say "OK  torch sees the GPU: CUDA build $cuda";; *) say "NO  torch sees no GPU: CUDA build ${cuda:-?}";; esac
if "$py" -c 'from vllm import LLM' >/dev/null 2>/tmp/vllm-import.log; then say "OK  vllm import: from vllm import LLM"
else say "NO  vllm import: $(tail -1 /tmp/vllm-import.log)"; fi
"$py" -c 'import kuzu' >/dev/null 2>&1 && say "OK  python module: kuzu (embedded graph DB, no server)" \
    || say "NO  python module: kuzu (pip install kuzu; embedded alternative to Neo4j for Graphiti)"
java_major=$(java -version 2>&1 | sed -n 's/.*version "\(1\.\)\{0,1\}\([0-9]*\).*/\2/p' | head -1)
[ "${java_major:-0}" -ge 17 ] 2>/dev/null && say "OK  java >= 17 for Neo4j 5" \
    || say "NO  java ${java_major:-none} < 17: Neo4j 5 needs a user-space JDK 21 (no root needed)"
# 5. Disk and ports
say "OK  disk free here: $(df -h . | awk 'NR==2 {print $4}')"
for port in 8000 7474 7687; do
    if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then say "NO  port $port: already in use"
    else say "OK  port $port: free"; fi
done
# 6. Optional: vLLM as an OpenAI-compatible server (what Mem0/Graphiti/TransMem would call)
if [ "${SERVE:-0}" = 1 ]; then
    if "$py" -c "import vllm" >/dev/null 2>&1; then
        model=${MODEL:-Qwen/Qwen3-1.7B}
        "$py" -m vllm.entrypoints.openai.api_server --model "$model" --port 8000 --max-model-len 8192 \
            --gpu-memory-utilization 0.5 > /tmp/vllm-check.log 2>&1 &
        pid=$!
        ok=0
        for _ in $(seq 60); do
            sleep 5
            if curl -s -m 5 http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then ok=1; break; fi
        done
        if [ $ok = 1 ]; then
            reply=$(curl -s -m 60 http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
                -d "{\"model\": \"$model\", \"messages\": [{\"role\": \"user\", \"content\": \"Say OK.\"}], \"max_tokens\": 5}")
            say "OK  vllm openai server: $model answered: $(echo "$reply" | head -c 200)"
        else
            say "NO  vllm openai server: not up after 5 min; last lines of /tmp/vllm-check.log:"
            tail -15 /tmp/vllm-check.log | tee -a "$out"
        fi
        kill $pid 2>/dev/null; wait $pid 2>/dev/null
    else say "NO  vllm openai server: vllm not installed for $py"; fi
else
    say "--  vllm openai server: skipped (run with SERVE=1)"
fi
say "== written to $out"

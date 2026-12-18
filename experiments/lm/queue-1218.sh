#!/bin/sh
# docs/52 §5 and docs/53 on the HPC, one step per argument. Order of docs/53 §3:
#   sh experiments/lm/queue-1218.sh 0 1 2 t           (done 12/18)
#   for s in 3 10 7 t 4 5 6 8 T; do sh experiments/lm/queue-1218.sh $s; done   (a failed step does not stop the rest)
#   sh experiments/lm/queue-1218.sh 9 T               (after reading the pilot of step 8)
# 0  probe sets (CPU, minutes); the last two lines must read b9cca701b629 and 099b61e5e67b
# 1  no training: the real-v3 adapters (seed 777) on the probes and on the v3 tests not evaluated yet (rs ra rc rt);
#    the base model on rr-test, rl-test, rs-cross by answer, list scope and rule scope
# 2  A: view-rule on real-v3, seed 777, then the v3 tests and the probes
# 3  seeds 911 and 4041 of cad+, view-cut-bal and view-rule on real-v3, on the v3 tests
# 4  embedding scope modules: four frozen encoders, five trained scorers and the TPOUR-style run at lambda 0.5
# 5  G: the view-cut-bal answer step on the lists of the trained cross-bce scorer, and on the oracle lists
# 6  learning curve: 50 / 200 / 800 training families per kind x (cad+, view-cut-bal, view-rule)
# 7  Llama-3.1-8B-Instruct on real-v3: base (answer, list prompt, rule prompt), cad+, view-cut-bal, view-rule (777)
# 8  JustGRPO (docs/53): its code at a fixed commit, .venv-dllm, training rows, a 2-step pilot per condition, the
#    untrained LLaDA-8B-Instruct on rt-test and mt-test (150 families each)
# 9  JustGRPO training of both conditions (DLLM_STEPS, default 60) and their evaluation
# 10 competitors on real-v3, seed 777: cad++, dpo, grpo, grpo-tempo, tcft-mix
# t  tables of what has finished -> experiments/runs/tables-1218.md
# T  the paper's tables with intervals (scripts/paper_tables.py --ci) -> experiments/runs/paper-tables.md and .tex
# A step skips what is already done, so it can be run again after a stop. DRY=1 prints the commands only.
set -eu
cd "$(dirname "$0")/../.."
R=${RUN_DIR:-experiments/runs}
RUN="sh experiments/lm/run.sh"
PY=${PY_EVAL:-./.venv-bench/bin/python}
PY_DLLM=${PY_DLLM:-./.venv-dllm/bin/python}
D=$R/dllm-LLaDA-8B-Instruct
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
x() { echo "+ $*"; [ -n "${DRY:-}" ] || "$@"; }
GROUP=

FIRST="ms-test mt-test rj-test rf-test rk-test"  # the first real-v3 evaluation (docs/50 §6), REAL_TAG=v3
REST="rs-test ra-test rc-test rt-test"           # the other v3 tests, in folders of their own (REAL_TAG=v3-rest)
MOVED=$(for k in rs rt ms mt; do for p in stay cross shiftin shiftout; do printf '%s-%s ' "$k" "$p"; done; done)
PROBES="${MOVED}rr-test rl-test"
ADMIT_S="rs-test ra-test rc-test rf-test rj-test rt-test rk-test ms-test mt-test rr-test rl-test rs-stay rs-cross rs-shiftout"
ENC=intfloat/multilingual-e5-base

v3() {  # $1 training data, $2 runs, $3 stages ("realeval" or "train realeval"), $4 conditions, $5 seed
    x env REAL_TAG=v3 REAL_DATA=data/processed/lm-real-v3 REAL_SPLITS="$FIRST" TRAIN_DATA="$1" STAGES="$3" \
        CONDS="${4:-none}" SEEDS="${5:-777}" SFT0=no REAL_RUNS="$2" $RUN
    x env REAL_TAG=v3-rest REAL_DATA=data/processed/lm-real-v3 REAL_SPLITS="$REST" TRAIN_DATA="$1" STAGES=realeval \
        REAL_RUNS="$2" $RUN
}
probes() {  # $1 training data, $2 runs, $3 splits (default all), $4 modes (default the runs' own)
    x env REAL_TAG=probes REAL_DATA=data/processed/lm-real-probes REAL_MAXLEN=16384 REAL_SPLITS="${3:-$PROBES}" \
        TRAIN_DATA="$1" STAGES=realeval REAL_RUNS="$2" REAL_MODES="${4:-auto}" $RUN
}
dllm_eval() {  # $1 output folder, then evaluate options: LLaDA on rt-test and mt-test
    out=$1; shift
    [ -s "$out/summary.json" ] || x "$PY_DLLM" -m sook.lm.evaluate --backend llada --model GSAI-ML/LLaDA-8B-Instruct \
        --data data/processed/lm-real-v3 --splits rt-test mt-test --limit "${DLLM_LIMIT:-150}" --max-new-tokens 64 \
        --max-model-len 4096 --output "$out" "$@"
}
cells() {  # $1 split, then folders: factorial_cells.py over the folders that have that split
    s=$1; shift
    have=$(for f in "$@"; do if [ -s "$f/$s/metrics.json" ]; then printf '%s ' "$f"; fi; done)
    [ -n "$have" ] || return 0
    echo "#### $s${GROUP:+ ($GROUP)}"
    # shellcheck disable=SC2086
    "$PY" scripts/factorial_cells.py $have --split "$s" ${GROUP:+--group $GROUP}
    echo
}

for step in "$@"; do
    echo "== $(date '+%m-%d %H:%M') step $step"
    case $step in
    0) x env STAGES=probes $RUN ;;
    1)
        probes real-v3 "cad+-s777 view-cut-bal-s777"
        probes real-v3 base "rr-test rl-test rs-cross" "auto view view-rule"
        x env REAL_TAG=v3-rest REAL_DATA=data/processed/lm-real-v3 REAL_SPLITS="$REST" TRAIN_DATA=real-v3 \
            STAGES=realeval REAL_RUNS="cad+-s777 view-cut-bal-s777" $RUN
        ;;
    2)
        v3 real-v3 view-rule-s777 "train realeval" view-rule 777
        probes real-v3 view-rule-s777
        ;;
    3)
        for seed in 911 4041; do
            v3 real-v3 "cad+-s$seed view-cut-bal-s$seed view-rule-s$seed" "train realeval" "cad+ view-cut-bal view-rule" "$seed" \
                || echo "step 3: seed $seed stopped (see the .log files)"
        done
        ;;
    4)
        for enc in facebook/mcontriever "$ENC" BAAI/bge-m3 Qwen/Qwen3-Embedding-0.6B; do
            x env ADMIT_ENCODER="$enc" ADMIT_RUNS=frozen ADMIT_SPLITS="$ADMIT_S" STAGES=admit $RUN
        done
        x env ADMIT_ENCODER="$ENC" ADMIT_SPLITS="$ADMIT_S" SEEDS=777 STAGES=admit \
            ADMIT_RUNS="bi:bce cross:bce bi:trpo cross:bce+pref cross:bce+cons" $RUN
        x env ADMIT_ENCODER="$ENC" ADMIT_SPLITS="$ADMIT_S" SEEDS=777 STAGES=admit \
            ADMIT_RUNS=bi:trpo ADMIT_ARGS="--lam 0.5" ADMIT_TAG=lam05 $RUN
        ;;
    5)
        x env REAL_TAG=v3 REAL_DATA=data/processed/lm-real-v3 REAL_SPLITS="rj-test rk-test rc-test rt-test ms-test mt-test" \
            TRAIN_DATA=real-v3 STAGES=realeval REAL_RUNS=view-cut-bal-s777 REAL_MODES=view-file \
            REAL_SCOPE="$R/admit/$(basename "$ENC")-cross-bce-s777/eval" $RUN
        x env REAL_TAG=v3 REAL_DATA=data/processed/lm-real-v3 REAL_SPLITS="rj-test rk-test rc-test rt-test ms-test mt-test" \
            TRAIN_DATA=real-v3 STAGES=realeval REAL_RUNS=view-cut-bal-s777 REAL_MODES=view-oracle $RUN
        ;;
    6)
        x env REAL_VARIANTS="v3-f50 v3-f200 v3-f800" STAGES=realdata $RUN
        for n in f50 f200 f800; do
            v3 "real-v3-$n" "cad+-s777 view-cut-bal-s777 view-rule-s777" "train realeval" "cad+ view-cut-bal view-rule" 777
            probes "real-v3-$n" "cad+-s777 view-cut-bal-s777 view-rule-s777" "rr-test rs-shiftout rt-shiftout"
        done
        ;;
    7)
        for c in cad+ view-cut-bal view-rule; do
            ( export MODEL=meta-llama/Llama-3.1-8B-Instruct; v3 real-v3 "$c-s777" "train realeval" "$c" 777 ) \
                || echo "step 7: $c stopped (see its .log)"
        done
        ( export MODEL=meta-llama/Llama-3.1-8B-Instruct
          v3 real-v3 base realeval
          x env REAL_TAG=v3 REAL_DATA=data/processed/lm-real-v3 REAL_SPLITS="$FIRST" TRAIN_DATA=real-v3 STAGES=realeval \
              REAL_RUNS=base REAL_MODES="view view-rule" $RUN
          probes real-v3 "base cad+-s777 view-cut-bal-s777 view-rule-s777" "rr-test rs-cross rs-shiftout ms-cross" )
        ;;
    8)
        J=external/repos/JustGRPO
        [ -d "$J/.git" ] || x git clone -q https://github.com/LeapLabTHU/JustGRPO "$J"
        x git -C "$J" checkout -q 1a2fddb5c6655597e63081c0af5ebb718a849f39
        if [ ! -x "$PY_DLLM" ]; then  # LLaDA's remote code is written for transformers 4.51 (JustGRPO's requirements)
            x "${DLLM_BASE_PY:-python3}" -m venv --system-site-packages .venv-dllm
            x .venv-dllm/bin/pip install -q "transformers==4.51.3" "peft==0.17.1" accelerate
        fi
        x "$PY_DLLM" -c "import torch, transformers, peft, accelerate; assert torch.cuda.is_available(), 'no GPU'; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
        [ -s data/processed/dllm-justgrpo/manifest.json ] || x "$PY_DLLM" -m sook.lm.dllm build
        for c in ans view; do
            [ -s "$D/pilot-$c/pilot.json" ] || x "$PY_DLLM" scripts/justgrpo_sook.py --condition "$c" --pilot --output "$D/pilot-$c"
        done
        for mode in answer view view-rule view-oracle; do
            case $mode in answer) keep= ;; *) keep=--keep-cutoff ;; esac
            dllm_eval "$D/eval/base-$mode" --mode "$mode" $keep
        done
        cat "$D"/pilot-*/pilot.json 2>/dev/null || true
        ;;
    9)
        mkdir -p "$D"
        for c in ans view; do
            run=$D/justgrpo-$c-s777
            [ -e "$run/done" ] || x "$PY_DLLM" scripts/justgrpo_sook.py --condition "$c" --total-steps "${DLLM_STEPS:-60}" \
                --output "$run" 2>&1 | tee -a "$run.log"
            [ -n "${DRY:-}" ] || [ -e "$run/done" ] || { echo "step 9: $c training stopped (see $run.log)"; continue; }
            dllm_eval "$D/eval/justgrpo-$c-s777" --adapter "$run/adapter"
        done
        ;;
    10)
        for c in cad++ dpo grpo grpo-tempo tcft-mix; do
            v3 real-v3 "$c-s777" "train realeval" "$c" 777 || echo "step 10: $c stopped (see its .log)"
        done
        ;;
    T) x "$PY" scripts/paper_tables.py --ci | tee "$R/paper-tables.md" ;;
    t)
        out=$R/tables-1218.md
        {
            echo "# tables $(date '+%m-%d %H:%M')"
            for lm in "$R"/lm-Qwen3-8B "$R"/lm-Qwen3-8B-real-v2 "$R"/lm-Qwen3-8B-real-v3 "$R"/lm-Qwen3-8B-real-v3-f* \
                      "$R"/lm-Llama-3.1-8B-Instruct-real-v3; do
                [ -d "$lm" ] || continue
                echo "## $(basename "$lm") (2x2; same run names in two folders: the first is eval-real-v3, then v3-rest)"
                for s in $FIRST $REST; do cells "$s" "$lm"/eval-real-v3/* "$lm"/eval-real-v3-rest/*; done
                GROUP=reversed; cells ra-test "$lm"/eval-real-v3-rest/*; GROUP=
            done
            echo "## probes"
            "$PY" scripts/probe_report.py "$R"/lm-Qwen3-8B-real-v3*/eval-real-probes/* 2>/dev/null || true
            echo "## scope step (exact / precision / recall / rule exact)"
            "$PY" - "$R" <<'E'
import glob, json, sys
for p in sorted(glob.glob(f"{sys.argv[1]}/lm-Qwen3-8B-real-v3*/eval-real-*/*/*/metrics.json")):
    s = json.load(open(p)).get("scope")
    if s:
        part = p.split("/")
        print("|", " | ".join(part[-5:-1]), "|", " | ".join(f"{100 * s[k]:.1f}" if s.get(k) is not None else ""
                                                         for k in ("exact", "precision", "recall", "rule_exact")), "|")
E
            echo "## multi_statute: wrong outputs by question (real-v3, seed 777)"
            v=$R/lm-Qwen3-8B-real-v3/eval-real-v3
            have=$(for r in cad+-s777 view-cut-bal-s777 view-rule-s777; do if [ -s "$v/$r/ms-test/metrics.json" ]; then printf '%s ' "$v/$r"; fi; done)
            # shellcheck disable=SC2086
            [ -z "$have" ] || "$PY" scripts/real_breakdown.py $have --split ms-test
            echo "## embedding scope modules"
            cat "$R/admit/report.md" 2>/dev/null || echo "(not run yet)"
            echo "## JustGRPO pilot"
            cat "$D"/pilot-*/pilot.json 2>/dev/null || echo "(not run yet)"
        } | tee "$out"
        ;;
    *) echo "unknown step $step"; exit 1 ;;
    esac
done

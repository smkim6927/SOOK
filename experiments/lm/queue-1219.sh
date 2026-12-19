#!/bin/sh
# docs/53 §8–9 on the HPC, after the loop of queue-1218.sh has finished, one step per argument:
#   sh experiments/lm/queue-1219.sh b r t 2>&1 | tee -a experiments/runs/queue-1219.log
#   then, after reading the pilot of step 8:  sh experiments/lm/queue-1218.sh 9 T
# b  the base model with the rule prompt and with oracle scope (the program alone) on the v3 tests
# r  role ablation: view-rule (seed 777) on real-v3-with-rr = real-v3's training and dev rows unchanged (the first
#    4,800 and 1,216 lines) plus 150 training and 38 dev role families: statute train and dev files with the cutoff
#    between a version's promulgation and effect, half naming each date (13 laws, none of them in rr-test).
#    Then the v3 tests, rr-test and rl-test. The data line must read dc0c34a16f64.
# t  the ablation against view-rule on real-v3, and the tables with the new rows -> experiments/runs/tables-1219.md
# A step skips what is already done, so it can be run again after a stop. DRY=1 prints the commands only.
set -eu
cd "$(dirname "$0")/../.."
R=${RUN_DIR:-experiments/runs}
RUN="sh experiments/lm/run.sh"
PY=${PY_EVAL:-./.venv-bench/bin/python}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
x() { echo "+ $*"; [ -n "${DRY:-}" ] || "$@"; }

FIRST="ms-test mt-test rj-test rf-test rk-test"  # as in queue-1218.sh: REAL_TAG=v3
REST="rs-test ra-test rc-test rt-test"           # REAL_TAG=v3-rest
V=$R/lm-Qwen3-8B-real-v3
W=$R/lm-Qwen3-8B-real-v3-with-rr

v3() {  # $1 training data, $2 runs, $3 stages, $4 conditions, $5 modes: the v3 tests in the folders of queue-1218.sh
    x env REAL_TAG=v3 REAL_DATA=data/processed/lm-real-v3 REAL_SPLITS="$FIRST" TRAIN_DATA="$1" STAGES="$3" \
        CONDS="${4:-none}" SEEDS=777 SFT0=no REAL_RUNS="$2" REAL_MODES="${5:-auto}" $RUN
    x env REAL_TAG=v3-rest REAL_DATA=data/processed/lm-real-v3 REAL_SPLITS="$REST" TRAIN_DATA="$1" STAGES=realeval \
        REAL_RUNS="$2" REAL_MODES="${5:-auto}" $RUN
}
pair() {  # $1 split, $2 A folder, $3 B folder, then paired_bootstrap options; skipped while either is missing
    s=$1; a=$2; b=$3; shift 3
    if [ -s "$a/$s/metrics.json" ] && [ -s "$b/$s/metrics.json" ]; then
        echo "#### $s: $(basename "$(dirname "$a")")/$(basename "$a") vs $(basename "$(dirname "$b")")/$(basename "$b") $*"
        x "$PY" scripts/paired_bootstrap.py --split "$s" --a "$a" --b "$b" --draws 1000 "$@" || echo "(failed)"
        echo
    fi
}

for step in "$@"; do
    echo "== $(date '+%m-%d %H:%M') step $step"
    case $step in
    b) v3 real-v3 base realeval none "view-rule view-oracle" ;;
    r)
        [ -s data/processed/lm-real-v3-with-rr/manifest.json ] || x "$PY" -m sook.lm.real --variant v3-with-rr --size 5400
        x "$PY" -c "import hashlib, sys; [print(hashlib.sha256(open(p, 'rb').read()).hexdigest()[:12], p) for p in sys.argv[1:]]" \
            data/processed/lm-real-v3/manifest.json data/processed/lm-real-v3-with-rr/manifest.json
        v3 real-v3-with-rr view-rule-s777 "train realeval" view-rule
        x env REAL_TAG=probes REAL_DATA=data/processed/lm-real-probes REAL_MAXLEN=16384 REAL_SPLITS="rr-test rl-test" \
            TRAIN_DATA=real-v3-with-rr STAGES=realeval REAL_RUNS=view-rule-s777 $RUN
        ;;
    t)
        {
            echo "# $(date '+%m-%d %H:%M') role ablation (A: + role families, B: real-v3), and the program alone"
            for g in "" basis_effective basis_promulgated; do
                pair rr-test "$W/eval-real-probes/view-rule-s777" "$V/eval-real-probes/view-rule-s777" ${g:+--group $g}
            done
            pair rl-test "$W/eval-real-probes/view-rule-s777" "$V/eval-real-probes/view-rule-s777"
            for s in $FIRST; do pair "$s" "$W/eval-real-v3/view-rule-s777" "$V/eval-real-v3/view-rule-s777"; done
            for s in $REST; do pair "$s" "$W/eval-real-v3-rest/view-rule-s777" "$V/eval-real-v3-rest/view-rule-s777"; done
            for s in $FIRST; do pair "$s" "$V/eval-real-v3/view-rule-s777" "$V/eval-real-v3/base-view-oracle"; done
            x "$PY" scripts/paper_tables.py --tables main probes --out "$R/paper-tables-1219"
        } 2>&1 | tee "$R/tables-1219.md"
        ;;
    *) echo "unknown step $step"; exit 1 ;;
    esac
done

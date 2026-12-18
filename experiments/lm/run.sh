#!/bin/sh
# Diagnose (RQ1/RQ2) and train-and-compare (RQ3) on one A100 40GB, stage by stage. Finished work is
# skipped (each stage checks its own outputs), so the script can be re-run after a stop.
#   STAGES="data diag factorial atoke" sh experiments/lm/run.sh        # inference only
#   STAGES="train eval report" sh experiments/lm/run.sh                # every condition, seed 777
#   STAGES="train eval report" SEEDS=911 CONDS="sir dpo" SFT0=no sh experiments/lm/run.sh
#                                                                       # main comparison, one more seed
#   STAGES="train eval report" CONDS="conf repair cfr-sup cfr rlcr-only cfr-nopen cfr-noown" SFT0=no \
#       sh experiments/lm/run.sh                                        # calibrated failure repair (docs/38)
# Two machines (docs/40 section 7): the GPU server runs every stage but api; a machine that can reach
# OpenRouter runs `data` and `api` with any Python >= 3.11 and no packages (PY_EVAL=$(command -v python3)),
# and its run folders' summary.json, config.json and metrics.json are copied back before `report`.
# Two Python environments on the GPU server:
#   PY_EVAL   vLLM + transformers (generation; default ./.venv-bench/bin/python)
#   PY_TRAIN  training (default ./.venv-lm/bin/python): the bench env's torch and transformers plus
#             peft and accelerate, built by `sh scripts/setup_train_env.sh`
# Stages
#   data       build data/processed/jtd-factorial and data/processed/lm (CPU, about a minute)
#   diag       ExAnte, Belief-R (direct, cot), ALTER (hints, explicit, shuffled) with the base model
#   factorial  base model on the factorial and v2 test splits: direct, solve (oracle reading), then cot,
#              solve_cot; the 2x2 analysis table
#   atoke      AToKe recency/staleness pairs from the archived bench run (CPU)
#   train      per seed: stage 1 cad at the ranks CONDS start from (R_HEAD for the conditions with the
#              impact head, the matched rank for the rest) and sft0 (SFT0=no skips it); then CONDS in order.
#              CFR stage-2 conditions first sample the cad model's own drafts (PY_EVAL, once per cad run);
#              cfr starts from cfr-sup and rlcr-only from conf, so list those before them in CONDS
#   eval       every finished adapter and the base model on the twelve lm splits (again after a retrain)
#   goldnll    gold-answer NLL of every finished adapter on the same dev examples (likelihood displacement,
#              docs/38 H12) -> $lm/goldnll-dev.json
#   api        untrained API models (OpenRouter) on the same lm splits and diagnostics: API_MODELS="<id> ...",
#              API_MODES="recall view view-oracle view-list view-list-oracle" (view before view-list, which reuses
#              its scope replies) adds prompt-only comparisons on
#              API_MODE_SPLITS (default f-test v2-test_iid); API_MAIN=no skips the 12 splits and diagnostics;
#              API_TAG names a variant (e.g. reasoning on) and API_MAX_NEW_TOKENS raises the output budget;
#              API_DATA and API_FACTORIAL point the API_MODES runs at another build (the fresh test set, or
#              API_DATA=data/processed/lm-real with API_MODE_SPLITS="rs-test ra-test"); API_LIMIT=<families> caps a split;
#              API_EXTRA (JSON merged into each request), key from OPENROUTER_API_KEY in the environment;
#              check prices first: python scripts/api_cost.py --model <id> ...
#   ablate     eval-only comparisons on finished adapters: ABL_RUNS="<run> ...", ABL_MODES (default recall view
#              view-oracle view-list view-list-oracle), ABL_SPLITS (default f-test v2-test_iid) -> $lm/eval/<run>-<mode>
#   diagrun    ExAnte, Belief-R, ALTER on finished adapters: DIAG_RUNS="<run> ..." -> $runs/diag-<model>-<run>
#   fresh      a fresh factorial test set (FRESH_SEED, default 2027) and the final score of FRESH_RUNS="base <run> ..."
#              on it, once -> $lm/eval-fresh/<run>
#   realdata   data/processed/lm-real and data/processed/lm-mix from SOOK-Real (docs/46); unpacks
#              data/release/SOOK-Real-v0.zip into data/processed/real when that folder is empty
#   realeval   SOOK-Real test sets (rs-test, ra-test; v1: REAL_TAG=v1 REAL_DATA=data/processed/lm-real-v1
#              REAL_SPLITS="rc-test rf-test" -> $lm/eval-real-v1, docs/48) for REAL_RUNS="base <run> ..." and REAL_MODES (default
#              auto = the run's own decoding; or evaluate modes, e.g. "answer recall cutoff-meta s2a audit view") -> $lm/eval-real/<run>[-<mode>]
#   probes     evaluation-only probe sets over the real records (docs/52): role (rr), long (rl), and per kind a
#              moved cutoff (stay, cross) and shifted dates (shiftin, shiftout) -> data/processed/lm-real-probes;
#              run it before realdata when a variant trains on rr or rl (REAL_VARIANTS="v3-with-rr")
#   admit      embedding scope modules (docs/52): ADMIT_ENCODER (a hub id), ADMIT_RUNS="bi:bce cross:bce bi:trpo
#              cross:bce+pref cross:bce+cons" (scorer:loss), ADMIT_KINDS (training kinds, default rs ra rc rj rt),
#              ADMIT_SPLITS (evaluated), ADMIT_ARGS (further options, named in the folder by ADMIT_TAG)
#              -> $runs/admit/<encoder>-<scorer>-<loss>[-<tag>]-s<seed>;
#              ADMIT_RUNS=frozen scores the untrained encoder by cosine (E1). Their lists go to the answer step
#              with REAL_MODES=view-file REAL_SCOPE=<that folder>/eval in realeval
#   report     experiments/lm/results-<model>.md
# Training data (docs/47 table 4): TRAIN_DATA=real or TRAIN_DATA=mix trains every stage on data/processed/lm-real or
# lm-mix and keeps those runs apart in $runs/lm-<model>-real or -mix; unset, the synthetic data/processed/lm.
# Variants: REAL_VARIANTS="f50 rs v1 v2 v3 v3-no-ms-no-mt v3-f50" STAGES=realdata builds lm-real-f50 (50 real families
# per kind), lm-real-rs (statutes only), lm-real-v1 (rs ra rc rf, docs/48), lm-real-v2 (v1 + rj rt and the rk test set,
# docs/49), lm-real-v3 (v2 + ms mt, docs/50), lm-real-v3-no-ms-no-mt (those two held out of training; their test sets
# are still written), ...; train on one with TRAIN_DATA=real-f50.
set -eu
cd "$(dirname "$0")/../.."
PY_EVAL=${PY_EVAL:-./.venv-bench/bin/python}
PY_TRAIN=${PY_TRAIN:-./.venv-lm/bin/python}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=${WANDB_PROJECT:-SOOK} WANDB_CONSOLE=${WANDB_CONSOLE:-off}
MODEL=${MODEL:-Qwen/Qwen3-8B}
tag=$(basename "$MODEL")
runs=${RUN_DIR:-experiments/runs}
lm=$runs/lm-$tag${TRAIN_DATA:+-$TRAIN_DATA}
train_data=${TRAIN_DATA:+--data data/processed/lm-$TRAIN_DATA}
SEEDS=${SEEDS:-777}
SFT0=${SFT0:-yes}
R_HEAD=${R_HEAD:-16}
MAX_PAIRS=${MAX_PAIRS:-1600}
# main comparison first, then ablations, then GRPO (slowest per step)
CONDS=${CONDS:-"sir dpo cad+ twinpo sir-pres twinipo sir-head sir-text sir-rev grpo"}
GRPO_STEPS=${GRPO_STEPS:-100}
# CFR selective repair: re-check outputs with confidence below the first tau; the others are a sweep
TAUS=${TAUS:-"0.5 0.7 0.9"}
mkdir -p "$runs" "$lm"

headed() { case "$1" in sir|sir-text|sir-pres|sir-rev) return 0 ;; *) return 1 ;; esac; }
drafted() { case "$1" in conf|repair|cfr-sup|cfr-nopen|cfr-noown) return 0 ;; *) return 1 ;; esac; }
# the run a condition starts from: a stage-2 run for the RLCR stage, else the stage-1 cad of its rank
init_for() {
    case $1 in
    cfr) echo "$lm/cfr-sup-s$2" ;;
    rlcr-only) echo "$lm/conf-s$2" ;;
    *) if headed "$1"; then echo "$lm/cad-r$R_HEAD-s$2"; else echo "$lm/cad-r$r_plain-s$2"; fi ;;
    esac
}
need() { [ -x "$1" ] || { echo "no python at $1 (set $2)"; exit 1; }; }

for stage in ${STAGES:-data diag factorial atoke train eval report}; do
    echo "== $(date +%H:%M) $stage"
    case $stage in
    data)
        need "$PY_EVAL" PY_EVAL
        [ -s data/processed/jtd-v2/manifest.json ] || "$PY_EVAL" scripts/build_jtd.py --release 2
        [ -s data/processed/jtd-factorial/manifest.json ] || "$PY_EVAL" scripts/build_jtd_factorial.py
        [ -s data/processed/lm/manifest.json ] || "$PY_EVAL" -m sook.lm.data
        # the same code builds the same bytes on every machine: compare these lines across machines
        "$PY_EVAL" -c "import hashlib, sys; [print(hashlib.sha256(open(p, 'rb').read()).hexdigest()[:12], p) for p in sys.argv[1:]]" \
            data/processed/jtd-v2/manifest.json data/processed/jtd-factorial/manifest.json data/processed/lm/manifest.json
        ;;
    diag)
        need "$PY_EVAL" PY_EVAL
        "$PY_EVAL" scripts/fetch_external.py --datasets exante beliefr alter
        "$PY_EVAL" -m evaluation.diagnose --model "$MODEL" --output "$runs/diag-$tag" \
            --conditions exante:qa beliefr:direct beliefr:cot alter:hints alter:explicit alter:shuffled
        ;;
    factorial)
        need "$PY_EVAL" PY_EVAL
        fsplits="test test_ood_depth test_ood_ops test_ood_roles test_ood_time test_ood_arity"
        vsplits="test_iid test_ood_ops test_ood_depth test_ood_roles test_ood_time test_ood_arity"
        for modes in "direct solve" "cot solve_cot"; do
            # shellcheck disable=SC2086
            "$PY_EVAL" -m evaluation.jtd_llm --data data/processed/jtd-factorial --splits $fsplits --modes $modes \
                --model "$MODEL" --output "$runs/jtdf-$tag"
            # shellcheck disable=SC2086
            "$PY_EVAL" -m evaluation.jtd_llm --data data/processed/jtd-v2 --splits $vsplits --modes $modes \
                --model "$MODEL" --reuse "$runs/jtd-llm-p1" --output "$runs/jtd-solve-$tag"
        done
        "$PY_EVAL" -m evaluation.factorial "$runs/jtdf-$tag" --data data/processed/jtd-factorial \
            --json "$runs/jtdf-$tag/factorial.json" | tee "$runs/jtdf-$tag/factorial.md"
        ;;
    atoke)
        need "$PY_EVAL" PY_EVAL
        bench=$(ls -d "$runs"/bench/Qwen3-8B 2>/dev/null | head -1)
        [ -n "$bench" ] && "$PY_EVAL" -m evaluation.atoke_pairs "$bench" | tee "$runs/atoke-pairs-$tag.md" \
            || echo "no archived bench run under $runs/bench (skipped)"
        ;;
    train)
        need "$PY_TRAIN" PY_TRAIN
        # fail here, not after the first model load, when the env cannot train on the GPU
        "$PY_TRAIN" -c "import torch, torch._dynamo, peft; assert torch.cuda.is_available(), 'no GPU'" \
            || { echo "PY_TRAIN cannot train here; rebuild it: sh scripts/setup_train_env.sh"; exit 1; }
        r_plain=$("$PY_TRAIN" -m sook.lm.train --model "$MODEL" --match-rank "$R_HEAD" | "$PY_TRAIN" -c "import json,sys; print(json.load(sys.stdin)['matched_rank'])")
        echo "LoRA rank: $R_HEAD + impact head (SIR) vs $r_plain (every other condition)"
        for seed in $SEEDS; do
            plain="" head=""
            for cond in $CONDS; do
                if headed "$cond"; then head="cad:$R_HEAD"; else plain="cad:$r_plain"; fi
            done
            specs="$plain $head"
            [ "$SFT0" = yes ] && specs="$specs sft0:$r_plain"
            for spec in $specs; do
                name=${spec%%:*} rank=${spec#*:}
                out="$lm/$name-r$rank-s$seed"
                [ -e "$out/done" ] && continue
                # shellcheck disable=SC2086
                "$PY_TRAIN" -m sook.lm.train --condition "$name" --rank "$rank" --seed "$seed" --model "$MODEL" --output "$out" \
                    $train_data 2>&1 | tee -a "$out.log"
                [ -e "$out/done" ] || { echo "training failed: $out (see $out.log)"; exit 1; }
            done
            for cond in $CONDS; do
                init=$(init_for "$cond" "$seed")
                out="$lm/$cond-s$seed"
                [ -e "$out/done" ] && continue
                [ -e "$init/done" ] || { echo "$cond starts from $init, which is not trained: put it earlier in CONDS"; exit 1; }
                if drafted "$cond" && [ ! -e "$init/drafts-train.done" ]; then
                    need "$PY_EVAL" PY_EVAL
                    "$PY_EVAL" -m sook.lm.drafts --model "$MODEL" --adapter "$init/adapter" 2>&1 | tee -a "$init/drafts-train.log"
                    [ -e "$init/drafts-train.done" ] || { echo "drafts failed: $init (see $init/drafts-train.log)"; exit 1; }
                fi
                case $cond in
                grpo|grpo-tempo|cfr|rlcr-only) extra="--max-steps $GRPO_STEPS --lr 1e-5 --accumulate 8" ;;
                *) extra="--max-pairs $MAX_PAIRS --lr 2e-5 --accumulate 8" ;;
                esac
                # shellcheck disable=SC2086
                "$PY_TRAIN" -m sook.lm.train --condition "$cond" --seed "$seed" --model "$MODEL" --init "$init" \
                    --output "$out" $extra $train_data 2>&1 | tee -a "$out.log"
                [ -e "$out/done" ] || { echo "training failed: $out (see $out.log)"; exit 1; }
            done
        done
        ;;
    eval)
        need "$PY_EVAL" PY_EVAL
        [ -s "$lm/eval/base/summary.json" ] || "$PY_EVAL" -m sook.lm.evaluate --model "$MODEL" --output "$lm/eval/base"
        for run in "$lm"/*-s*; do
            [ -e "$run/done" ] || continue
            name=$(basename "$run")
            [ "$lm/eval/$name/summary.json" -nt "$run/done" ] && continue  # done, and not retrained since
            # shellcheck disable=SC2086
            "$PY_EVAL" -m sook.lm.evaluate --model "$MODEL" --adapter "$run/adapter" --output "$lm/eval/$name" --tau $TAUS
        done
        ;;
    realdata)
        need "$PY_EVAL" PY_EVAL
        # the released files come with the repository (data/release); unpack them once
        [ -s data/processed/real/statute/test.jsonl ] && [ -s data/processed/real/appeal/test.jsonl ] \
            || "$PY_EVAL" -c "import zipfile; zipfile.ZipFile('data/release/SOOK-Real-v0.zip').extractall('data/processed/real')"
        [ -s data/processed/real/cited/test.jsonl ] && [ -s data/processed/real/facts/test.jsonl ] \
            || "$PY_EVAL" -c "import zipfile; zipfile.ZipFile('data/release/SOOK-Real-v1.zip').extractall('data/processed/real')"
        [ -s data/processed/real/joint/test.jsonl ] && [ -s data/processed/real/tenure/test.jsonl ] \
            || "$PY_EVAL" -c "import zipfile; zipfile.ZipFile('data/release/SOOK-Real-v2.zip').extractall('data/processed/real')"
        # multi (docs/50): four questions over the statute and tenure records, derived from the files unpacked above
        [ -s data/processed/real/multi_statute/test.jsonl ] && [ -s data/processed/real/multi_tenure/test.jsonl ] \
            || "$PY_EVAL" scripts/build_real_multi.py
        # KoLEG carries no licence file, so its test set is built here from the public repository (a fixed commit)
        # instead of being shipped; without network the rk-test split is skipped
        if [ ! -s data/processed/real/koleg/test.jsonl ]; then
            [ -d external/repos/KoLEG/.git ] || git clone -q https://github.com/ekgus9/KoLEG external/repos/KoLEG || true
            git -C external/repos/KoLEG checkout -q 34c09ec6a65c69f5db777fbdb853d07c4541e1fc 2>/dev/null \
                && "$PY_EVAL" scripts/build_real_public.py --only koleg || echo "no KoLEG test set (rk-test is skipped)"
        fi
        [ -s data/processed/lm/manifest.json ] || { echo "run the data stage first"; exit 1; }
        [ -s data/processed/lm-mix/manifest.json ] || "$PY_EVAL" -m sook.lm.real
        for v in ${REAL_VARIANTS:-}; do  # f<N>: N real families per kind; rs, ra: one kind only -> lm-real-<v>
            [ -s "data/processed/lm-real-$v/manifest.json" ] || "$PY_EVAL" -m sook.lm.real --variant "$v"
        done
        "$PY_EVAL" -c "import hashlib, sys; [print(hashlib.sha256(open(p, 'rb').read()).hexdigest()[:12], p) for p in sys.argv[1:]]" \
            data/processed/lm-real/manifest.json data/processed/lm-mix/manifest.json \
            $(for v in ${REAL_VARIANTS:-}; do echo "data/processed/lm-real-$v/manifest.json"; done)
        ;;
    probes)  # docs/52: built from the files realdata unpacked and built; the same bytes on every machine
        need "$PY_EVAL" PY_EVAL
        [ -s data/processed/real/multi_statute/test.jsonl ] || { echo "run the realdata stage first"; exit 1; }
        [ -s data/processed/real/probes-manifest.json ] || "$PY_EVAL" scripts/build_real_probes.py
        [ -s data/processed/lm-real-probes/manifest.json ] || "$PY_EVAL" -m sook.lm.real --probes
        "$PY_EVAL" -c "import hashlib, sys; [print(hashlib.sha256(open(p, 'rb').read()).hexdigest()[:12], p) for p in sys.argv[1:]]" \
            data/processed/real/probes-manifest.json data/processed/lm-real-probes/manifest.json
        ;;
    admit)  # docs/52: embedding scorers of the scope step, and frozen encoders by cosine (ADMIT_RUNS=frozen)
        need "$PY_TRAIN" PY_TRAIN
        enc=${ADMIT_ENCODER:-intfloat/multilingual-e5-base}
        train=; dev=
        for k in ${ADMIT_KINDS:-rs ra rc rj rt}; do train="$train $k-train"; dev="$dev $k-dev"; done
        splits=${ADMIT_SPLITS:-rs-test ra-test rc-test rj-test rt-test rk-test rf-test}
        for spec in ${ADMIT_RUNS:-frozen bi:bce cross:bce bi:trpo}; do
            if [ "$spec" = frozen ]; then
                out="$runs/admit/frozen-$(basename "$enc")"
                # shellcheck disable=SC2086
                [ -s "$out/report.json" ] || "$PY_TRAIN" -m sook.lm.admit eval --encoder "$enc" ${ADMIT_ARGS:-} \
                    --dev $dev --splits $splits --output "$out"
                continue
            fi
            for seed in $SEEDS; do
                out="$runs/admit/$(basename "$enc")-${spec%%:*}-${spec#*:}${ADMIT_TAG:+-$ADMIT_TAG}-s$seed"
                # shellcheck disable=SC2086
                [ -s "$out/log.json" ] || "$PY_TRAIN" -m sook.lm.admit train --encoder "$enc" ${ADMIT_ARGS:-} \
                    --kind "${spec%%:*}" --loss "${spec#*:}" --seed "$seed" --train $train --dev $dev --output "$out" 2>&1 | tee -a "$out.log"
                [ -s "$out/log.json" ] || { echo "training failed: $out (see $out.log)"; exit 1; }
                # shellcheck disable=SC2086
                [ -s "$out/eval/report.json" ] || "$PY_TRAIN" -m sook.lm.admit eval --encoder "$enc" --scorer "$out" \
                    --splits $splits --output "$out/eval"
            done
        done
        "$PY_TRAIN" -m sook.lm.admit report $(ls -d "$runs"/admit/frozen-* "$runs"/admit/*/eval 2>/dev/null) | tee "$runs/admit/report.md"
        ;;
    realeval)  # SOOK-Real test sets: REAL_RUNS="base cad+-s777 view-cut-bal-s777" REAL_MODES="answer view"
        need "$PY_EVAL" PY_EVAL
        [ -s data/processed/lm-real/rs-test.jsonl ] || { echo "run the realdata stage first"; exit 1; }
        for run in ${REAL_RUNS:?set REAL_RUNS to base and/or run folder names}; do
            if [ "$run" = base ]; then adapter=; else
                [ -e "$lm/$run/done" ] || { echo "skip $run: not trained"; continue; }
                adapter="--adapter $lm/$run/adapter"
            fi
            for mode in ${REAL_MODES:-auto}; do  # auto: the run's own decoding (view for scope-then-answer runs)
                out="$lm/eval-real${REAL_TAG:+-$REAL_TAG}/$run"; pick=
                [ "$mode" = auto ] || { out="$out-$mode"; pick="--mode $mode"; }
                case $mode in view|view-oracle|view-rule|view-file) keep=--keep-cutoff ;; *) keep= ;; esac
                [ "$mode" = view-file ] && out="$out-$(basename "$(dirname "${REAL_SCOPE:?set REAL_SCOPE to an admit eval folder}")")"
                # shellcheck disable=SC2086
                [ -s "$out/summary.json" ] || "$PY_EVAL" -m sook.lm.evaluate --model "$MODEL" $adapter $pick $keep \
                    --data "${REAL_DATA:-data/processed/lm-real}" --splits ${REAL_SPLITS:-rs-test ra-test} \
                    ${REAL_LIMIT:+--limit $REAL_LIMIT} ${REAL_MAXLEN:+--max-model-len $REAL_MAXLEN} \
                    ${REAL_SCOPE:+--scope-file $REAL_SCOPE} --output "$out"
            done
        done
        ;;
    ablate)  # eval-only comparisons on finished adapters (docs/44 3.7): ABL_RUNS="cad+-s777 view-cut-bal-s777"
        need "$PY_EVAL" PY_EVAL
        for run in ${ABL_RUNS:?set ABL_RUNS to run folder names}; do
            [ -e "$lm/$run/done" ] || { echo "skip $run: not trained"; continue; }
            for mode in ${ABL_MODES:-recall view view-oracle view-list view-list-oracle}; do
                out="$lm/eval/$run-$mode"
                case $mode in view|view-oracle) keep=--keep-cutoff ;; *) keep= ;; esac
                if [ "$mode" = view-list ]; then  # the scope replies of this adapter's view eval: list used, not rewritten
                    src="$lm/eval/$run"; [ -e "$src/f-test/scopes.jsonl" ] || src="$lm/eval/$run-view"
                    for f in "$src"/*/scopes.jsonl; do
                        [ -f "$f" ] || continue
                        to="$out/$(basename "$(dirname "$f")")"; mkdir -p "$to"
                        [ -f "$to/scopes.jsonl" ] || cp "$f" "$to/"
                    done
                fi
                [ -s "$out/summary.json" ] || "$PY_EVAL" -m sook.lm.evaluate --model "$MODEL" --adapter "$lm/$run/adapter" \
                    --mode "$mode" $keep --splits ${ABL_SPLITS:-f-test v2-test_iid} --output "$out"
            done
        done
        ;;
    diagrun)  # published diagnostics (ExAnte, Belief-R, ALTER) on finished adapters: DIAG_RUNS="cad+-s777 ..."
        need "$PY_EVAL" PY_EVAL
        "$PY_EVAL" scripts/fetch_external.py --datasets exante beliefr alter
        for run in ${DIAG_RUNS:?set DIAG_RUNS to run folder names}; do
            [ -e "$lm/$run/done" ] || { echo "skip $run: not trained"; continue; }
            "$PY_EVAL" -m evaluation.diagnose --model "$MODEL" --adapter "$lm/$run/adapter" --output "$runs/diag-$tag-$run" \
                --conditions exante:qa beliefr:direct alter:hints alter:explicit alter:shuffled
        done
        ;;
    fresh)  # a fresh factorial test set (new generator seed), scored once for the final table (docs/40 1.3)
        need "$PY_EVAL" PY_EVAL
        fseed=${FRESH_SEED:-2027}
        fd=data/processed/jtd-factorial-s$fseed
        ld=data/processed/lm-fresh-s$fseed
        fsplits="test test_ood_depth test_ood_ops test_ood_roles test_ood_time test_ood_arity"
        [ -s "$fd/manifest.json" ] || "$PY_EVAL" scripts/build_jtd_factorial.py --output "$fd" --seed "$fseed" --splits $fsplits
        [ -s "$ld/manifest.json" ] || "$PY_EVAL" -m sook.lm.data --factorial "$fd" --output "$ld" \
            --only $(for s in $fsplits; do printf 'f-%s ' "$s"; done)
        "$PY_EVAL" -c "import json,sys; m=json.load(open(sys.argv[1])); print('fresh files:', {k: v[:12] for k, v in m['files'].items() if not k.startswith('pairs')})" "$ld/manifest.json"
        for run in ${FRESH_RUNS:-}; do  # base, or run folder names; view adapters keep their own decoding mode
            out="$lm/eval-fresh/$run"
            [ -s "$out/summary.json" ] && continue
            if [ "$run" = base ]; then
                "$PY_EVAL" -m sook.lm.evaluate --model "$MODEL" --data "$ld" --factorial "$fd" \
                    --splits $(for s in $fsplits; do printf 'f-%s ' "$s"; done) --output "$out"
            else
                [ -e "$lm/$run/done" ] || { echo "skip $run: not trained"; continue; }
                # shellcheck disable=SC2086
                "$PY_EVAL" -m sook.lm.evaluate --model "$MODEL" --adapter "$lm/$run/adapter" --data "$ld" --factorial "$fd" \
                    --splits $(for s in $fsplits; do printf 'f-%s ' "$s"; done) --output "$out" --tau $TAUS
            fi
        done
        ;;
    goldnll)
        need "$PY_TRAIN" PY_TRAIN
        "$PY_TRAIN" -m sook.lm.goldnll --model "$MODEL" --base --output "$lm/goldnll-dev.json" "$lm"/*-s*
        ;;
    api)
        need "$PY_EVAL" PY_EVAL
        [ -n "${OPENROUTER_API_KEY:-}" ] || { echo "export OPENROUTER_API_KEY in this shell first"; exit 1; }
        [ -n "${API_MODELS:-}" ] || { echo "set API_MODELS to OpenRouter model ids"; exit 1; }
        [ -s data/processed/lm/manifest.json ] || { echo "run the data stage first"; exit 1; }
        "$PY_EVAL" scripts/fetch_external.py --datasets exante beliefr alter
        for m in $API_MODELS; do
            name=$(echo "$m" | tr '/:' '__')${API_TAG:+-$API_TAG}
            if [ "${API_MAIN:-yes}" = yes ]; then
                "$PY_EVAL" -m sook.lm.evaluate --backend openrouter --model "$m" ${API_EXTRA:+--api-extra "$API_EXTRA"} \
                    ${API_MAX_NEW_TOKENS:+--max-new-tokens $API_MAX_NEW_TOKENS} --output "$runs/api-lm/$name" --tau $TAUS
                "$PY_EVAL" -m evaluation.diagnose --backend openrouter --model "$m" ${API_EXTRA:+--api-extra "$API_EXTRA"} \
                    --output "$runs/api-diag/$name" \
                    --conditions exante:qa beliefr:direct alter:hints alter:explicit alter:shuffled
            fi
            # prompt-only comparisons on the split pair that shows the leak (docs/44 3.7): recall (Asai-style),
            # view and view-oracle (scope-then-answer, cutoff line kept), view-list(-oracle) (list, no rewrite)
            for mode in ${API_MODES:-}; do
                case $mode in view|view-oracle|view-rule) keep=--keep-cutoff ;; *) keep= ;; esac
                if [ "$mode" = view-list ]; then  # the same scope replies as view: the list is used, not rewritten
                    for f in "$runs/api-lm/$name-view"/*/scopes.jsonl; do
                        [ -f "$f" ] || continue
                        to="$runs/api-lm/$name-view-list/$(basename "$(dirname "$f")")"
                        mkdir -p "$to"
                        [ -f "$to/scopes.jsonl" ] || cp "$f" "$to/"
                    done
                fi
                "$PY_EVAL" -m sook.lm.evaluate --backend openrouter --model "$m" ${API_EXTRA:+--api-extra "$API_EXTRA"} \
                    ${API_MAX_NEW_TOKENS:+--max-new-tokens $API_MAX_NEW_TOKENS} --mode "$mode" $keep \
                    ${API_DATA:+--data "$API_DATA"} ${API_FACTORIAL:+--factorial "$API_FACTORIAL"} ${API_LIMIT:+--limit $API_LIMIT} \
                    --splits ${API_MODE_SPLITS:-f-test v2-test_iid} --output "$runs/api-lm/$name-$mode"
            done
        done
        ;;
    report)
        need "$PY_EVAL" PY_EVAL
        out=experiments/lm/results-$tag.md
        {
            echo "# SOOK LM results ($MODEL)"
            echo
            echo "## Trained conditions (lm splits, greedy)"
            "$PY_EVAL" -m sook.lm.evaluate --report "$lm"/eval/*
            echo
            if [ -d "$runs/api-lm" ]; then
                echo "## Untrained API models (OpenRouter, same prompts)"
                "$PY_EVAL" -m sook.lm.evaluate --report "$runs"/api-lm/*
                echo
                for d in "$runs"/api-diag/*; do [ -d "$d" ] && "$PY_EVAL" -m evaluation.diagnose --report "$d"; done
                echo
            fi
            [ -d "$runs/diag-$tag" ] && "$PY_EVAL" -m evaluation.diagnose --report "$runs/diag-$tag"
            for d in "$runs/diag-$tag"-*; do [ -d "$d" ] && "$PY_EVAL" -m evaluation.diagnose --report "$d"; done
            if [ -d "$lm/eval-fresh" ]; then
                echo "## Fresh factorial test (seed ${FRESH_SEED:-2027}, scored once)"
                "$PY_EVAL" -m sook.lm.evaluate --report "$lm"/eval-fresh/*
                echo
            fi
            echo
            [ -s "$runs/jtdf-$tag/factorial.md" ] && { echo "## 2x2 factorial, base model"; cat "$runs/jtdf-$tag/factorial.md"; }
            echo
            [ -s "$runs/atoke-pairs-$tag.md" ] && { echo "## AToKe pairs"; cat "$runs/atoke-pairs-$tag.md"; }
        } > "$out"
        echo "wrote $out (aggregates only; commit it, keep predictions private)"
        ;;
    *) echo "unknown stage $stage"; exit 1 ;;
    esac
done

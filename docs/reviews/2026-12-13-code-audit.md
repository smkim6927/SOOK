# Audit: sook LM pipeline (branch feature/diagnose-and-train, HEAD 074da8d)

What this repo does: It fine-tunes Qwen3-8B with LoRA on the SOOK-JTD reasoning cases, then scores the adapters on 12 test splits, including a 2x2 "cutoff x correction" analysis. The new CFR part trains the model to add a confidence to each output and to repair a draft answer, then at test time it repairs the low-confidence outputs. Load assumed: one researcher, one A100 40GB, long sequential jobs, no concurrency. What matters most is a silent error in data, labels or metrics.

## Must fix

1. **The logged draft NLL counts the confidence tokens, so the H12 check against cad+ compares different things** (`src/sook/lm/train.py:L379-381`)
   - **What this is:** For each world, CFR training logs the draft loss as `nll` (in training.jsonl and W&B `train/nll`). Doc 38 (sections 3.3 and H12) compares this number with cad+'s `nll` to show the gold-answer NLL does not go up.
   - **Problem:** For conf, cfr-sup, cfr-nopen and cfr-noown, the draft target is the answer plus the `"confidence"` block. About a third of the target text is confidence numbers, and those numbers are hard to predict. cad+ logs NLL over answer tokens only. So the same answer likelihood shows up as a higher `nll`, and H12 can fail (or pass) for the wrong reason.
   - **Fix:** Keep the training loss. Also log an answer-only NLL: find `cut = text.find(', "confidence"')`, count the response tokens whose offset ends at or before `cut`, set the labels after them to -100 in a copy, and log `nll_answer`. About 5 lines.
   - **If we skip it:** H12 ("gold NLL does not rise; reject above 1.5x cad+") is judged on a number that is not the gold NLL.
   - **Running job:** Training itself is not affected. The `nll` already logged for conf, cfr-sup, cfr-nopen and cfr-noown is not comparable with cad+. The `repair` run is fine, because its draft has no confidence block. No retraining is needed. For H12, score the gold answers with each final adapter afterwards (one forward pass per training world).

2. **AURC changes when you reorder outputs that have the same confidence** (`src/sook/lm/cfr.py:L214-218`)
   - **What this is:** AURC (area under the risk-coverage curve) sorts outputs by confidence and averages the error rate of each top-i prefix.
   - **Problem:** Ties keep their input order (example order, then R before D). The confidences are mostly a few discrete values (0.17 … 0.83, which are the training targets), so ties are huge. I checked it: `calibration([(0.8, False), (0.8, True)])` gives AURC 0.75, and the reverse order gives 0.25. In a realistic simulation (4800 outputs, 5 levels), random tie orders moved AURC between 0.206 and 0.220. The current order gave 0.219.
   - **Fix:** Score each tie group at its end:
     `for q, g in groupby(ranked, key=lambda x: x[0]): g = list(g); i += len(g); errors += sum(1 - c for _, c in g); aurc += len(g) * errors / i`, then divide by `len(given)`. When there are no ties, this gives the same result as now.
   - **If we skip it:** H8 AURC differences between conf, cfr-sup, cfr and rlcr-only can come from row order rather than from the model.
   - **Running job:** The AURC in every confidence-decoded eval is affected (conf, cfr-sup, cfr-nopen, cfr-noown, cfr, rlcr-only). After the fix, run `python -m sook.lm.evaluate --rescore <eval folders>`. It uses the cached replies, so no GPU and no rerun are needed.

## Should fix

3. **Calibration silently drops outputs with no confidence, including every output of an unparsed draft** (`src/sook/lm/cfr.py:L206-209`, `src/sook/lm/evaluate.py:L150-151`, report `L228-256`)
   - **What this is:** ECE, Brier and AURC use only the outputs that have a confidence. The count of dropped outputs goes into metrics.json as `missing`.
   - **Problem:** An unparsed or cut-off draft has every output wrong and no confidence, so it disappears from the calibration numbers. RLCR training charges the maximum Brier (1) for a missing confidence, and inference treats a missing confidence as "unsure" (it gets flagged). The report table does not show `missing`.
   - **Fix:** Score a missing confidence as q = 0, which matches inference, and add a `missing` column to `report_cfr`. Then rescore.
   - **If we skip it:** Runs with more parse failures get better-looking ECE and Brier.

4. **The reply cache is keyed by the adapter path, not the adapter weights** (`src/sook/lm/evaluate.py:L89,L122`, `experiments/lm/run.sh:L143`)
   - **What this is:** Replies and repairs are cached under sha(model, adapter path, max tokens + prompt). run.sh skips any run whose eval `summary.json` exists.
   - **Problem:** Say you retrain a condition into the same folder after a fix. The eval stage then skips it, because the old summary.json is still there. If you delete only summary.json, the old adapter's replies are reused with no warning.
   - **Fix:** Add the adapter file's `st_mtime_ns` to `tag` and store `tag` in summary.json, so rescore reuses the stored tag. In run.sh, skip only when the summary is newer: `[ "$lm/eval/$name/summary.json" -nt "$run/done" ] && continue`.
   - **If we skip it:** After any retrain, the paper tables can show the old model's numbers.

5. **The CFR ablations are not paired: each condition gets a different pair order and different corruptions** (`src/sook/lm/train.py:L504`)
   - **What this is:** `rng = Random(f"lm/{seed}/{condition}")` drives both the pair order and `corrupt` / `training_flags`.
   - **Problem:** cfr-sup and cfr-nopen differ only in gamma, but with seed 777 they see the 1600 pairs in a different order and get different corrupted drafts and flags. So "cfr-sup minus cfr-nopen" (H10) mixes gamma with random-stream noise. Doc 37 8.6 measured seed noise of up to 9 points.
   - **Fix:** `Random(f"lm/{args.seed}/" + ("cfr" if cfg.get("objective") == "cfr" else args.condition))`. Old conditions keep their streams. cfr-sup and cfr-nopen then draw identical corruptions, and all CFR runs share one pair order.
   - **If we skip it:** H10/H11 can be decided by data order. This does not invalidate the running job. Apply it before the seed-911 runs.

6. **The RLCR reward used in training is an untested inline copy** (`src/sook/lm/train.py:L424-425` vs `src/sook/lm/cfr.py:L197-199`)
   - **What this is:** `reward_rlcr` has unit tests, but nothing outside the tests calls it. `step_loss` rebuilds the formula inline (`-1.0 if x is None else x[0] - x[1]`).
   - **Problem:** If someone changes the tested function (for example the unparsed penalty), training keeps the old rule and the tests still pass.
   - **Fix:** In `step_loss`, take the rewards from `C.reward_rlcr(e, t)` and keep `rlcr_terms` only for the acc/brier logs.
   - **If we skip it:** The tested reward and the trained reward can drift apart.

## Nice to have

7. **Two forms for a decision value, and five copies of `read()`** (`train.py:L88-89,L345-354`; `read` in `data.py:L153`, `evaluate.py:L40`, `drafts.py:L18`, `train.py:L233`, `factorial.py:L117`)
   - **What this is:** train.py compares decisions as tuples (`_value`, `reward`). cfr.py and evaluate.py use [label, amount] lists. I checked every comparison and all of them are consistent today.
   - **Problem:** A future helper that compares a tuple with a list fails silently (`("a", 1) != ["a", 1]`).
   - **Fix:** Make `reward` use `cfr.outputs_of(obj)` against `ex["gold"]`, drop `_value` where it is only used for comparison, and keep one `read()`.
   - **If we skip it:** A silent-mismatch trap stays in the code, and about 15 extra lines.

8. **RL sampling partly follows the model's generation_config** (`train.py:L415-420`)
   - **What this is:** GRPO/RLCR samples pass `temperature=1.0, top_p=1.0` but no `top_k`. Qwen3-8B's generation_config sets `top_k=20` and lists `<|endoftext|>` (also the pad id) as a second stop token.
   - **Problem:** The RL samples come from a top-20 sampler, not from the policy that the Brier term is meant to calibrate. A sample that stops on `<|endoftext|>` is not cut, so its trailing pad tokens get trained with its advantage. That case is rare after SFT.
   - **Fix:** Pass `top_k=0`, and cut at the first token in `generation_config.eos_token_id`.
   - **If we skip it:** RLCR calibrates to a slightly different sampler. Small effect.

I left out 4 smaller findings: the HF fallback ignores n when it sizes sampling batches; a partial last JSONL line after a kill crashes resume; resumed runs re-log steps; the corruption RNG restarts on resume.

Checked and correct:
- The training repair prompt and the inference repair prompt are byte-identical for the same draft and flags (2555/2555 real train pairs): masks, decision rendering and flag order all match.
- The repair token weights line up with the labels under left padding and `logits_to_keep`.
- The confidence targets match `fields`.
- When all RLCR samples are unparsed, the step returns no gradient.
- The reply and repair caches are separate files, and rescore restores mode and tau.
- In every "after" family, C10 and C11 have the same gold (all six f splits) and their prompts differ by one line.
- The bootstrap is per family.
- Gold and prediction value types match in every scorer.
- The stage chaining and skip logic in run.sh are right.
- All 178 tests pass in both venvs (transformers 4.56.2 and 5.19).

Verdict: The training data, repair inputs, labels and the 2x2 leak analysis are sound. First fix 1 (logging) and 2 (AURC, then rescore). Neither needs a GPU rerun.
Lean: -15 lines, -0 dependencies possible.
Not checked: The GPU paths on the server (vLLM 0.32 seeding for n>1, LoRA loading, memory), the server's actual drafts, logs and W&B, real Qwen tokenizer offsets (no hub access here, so only the toy tokenizer was used), jtd_llm beyond `answer`/`last_json`, the internals of the resolver and checker, and the v2 data build.

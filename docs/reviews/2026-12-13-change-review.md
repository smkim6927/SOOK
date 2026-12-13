What this change does: It adds three new numbers to the 2x2 analysis (leak effect, apply cost, revise cost, each with family-bootstrap intervals). It also adds `--rescore`, which recomputes every metric from cached replies without generating anything. Then it adds calibrated failure repair (CFR): the model learns to print a confidence for each output and to repair a corrupted draft, then goes through an RLCR stage. At test time it re-checks only the outputs whose confidence is below tau.

Load assumed: one researcher, one A100, long jobs run one after another (from the task and `experiments/lm/run.sh`).

Checked and fine:
- Tests: 178 passed with transformers 4.56.2 and with 5.19 / peft 0.22.
- Old cache files still work. A script (`/tmp/oldeval/check_cache.py`) filled a cache with the old `evaluate.run` from f87b4fa, then ran the new `--rescore` on it. Nothing was generated and every metric came out the same. The key is still `sha256(tag + prompt)[:16]` with the same tag. Lookup is now by key only, which is safe because no split has two ids with the same prompt.
- The leak-effect premise holds. In all 899 "after" families across every factorial split, C10 and C11 have the same gold.
- All callers of `outputs_of`, `Encoder.prompt`, `logps`, `response` and `step_loss` are updated, and nothing else read the old `E_C11_before/after` keys. The new reference-model condition (dpo, twinpo, twinipo, sir) selects the same runs as the old one.
- Train and test match. Both build the repair prompt with the same function, list outputs in the same order, and show no gold values (only output names, which the query already lists). Prompts are at most about 2.3k tokens, so neither side cuts them. RLCR replies are at most about 150 tokens, well under the 320-token limit.

## Must fix

1. **The logged training NLL is no longer the gold-answer NLL in four conditions** (`src/sook/lm/train.py:L366-381`)
   - **What this is:** Every stage-2 step logs `nll`, the mean loss per token on the gold answer. docs/37 compares this number across conditions (cad+ is 0.025). H12 in docs/38 is rejected if CFR's draft NLL goes above 1.5x cad+ (0.0375).
   - **Problem:** In conf, cfr-sup, cfr-nopen and cfr-noown, the row being scored is the answer plus the confidence block (confirmed with `/tmp/h12/check_nll_rows.py`). The confidence targets come from only 4 samples, so they are noisy, and even a perfect model pays for that noise. When the cad model gets an output right 90% of the time, that costs about 0.8 nats per output (0.38 nats at 97%). A response has about 93 tokens and 3.8 outputs, so the confidence block adds about 0.015 to 0.033 per token.
   - **Concrete case:** The gold-answer tokens behave exactly like cad+ (0.025), and cad r17 is right on 90% of train outputs. The logged `nll` is then about 0.058. H12 counts as "rejected", and the docs/37-style comparison says CFR hurts gold likelihood when it does not.
   - **Fix:** Leave the loss as it is and change only what gets logged: the answer part under `nll`, the confidence part under a new key. Using the offsets the code already has, count the response tokens that end before `, "confidence"`. Copy `labels[:1]`, set the positions after that count to -100, and log `O.nll(logits[:1], copy)`. About five lines.
   - **If we skip it:** H12 and the NLL comparison across conditions are decided by sampling noise in the confidence targets, not by the gold tokens.
   - **Running job:** Affected. `training.jsonl` and wandb `train/nll` for those four conditions include the confidence tokens. The model weights, eval metrics and the `repair` loss are not affected, so nothing needs retraining. After the job finishes, compute answer-only gold NLL from the final adapters (and from cad+ the same way) on a fixed set of train pairs. **Earlier eval folders:** no change.

## Should fix

2. **Training uses a copy of the RLCR reward, not the tested function** (`src/sook/lm/train.py:L422-425`, `src/sook/lm/cfr.py:L197-199`)
   - **What this is:** `cfr.reward_rlcr` is the reward the tests check. Training rebuilds it inline from `rlcr_terms` (`-1.0 if x is None else x[0] - x[1]`).
   - **Problem:** These are two copies that must change together, and only one is tested.
   - **Concrete case:** Someone changes the penalty for an unparsed reply in `reward_rlcr` from -1 to 0, or adds a weight. `test_rlcr` still passes, but the cfr and rlcr-only runs keep training on the old reward.
   - **Fix:** In train.py, use `rewards = torch.tensor([C.reward_rlcr(e, t) for t in texts], device=device)` and keep `terms` only for the acc/brier logs. Parsing each reply twice costs nothing next to generation.
   - **If we skip it:** A later change to the reward never reaches training, and nothing warns about it.

## Nice to have

3. **AURC depends on the order of outputs that have the same confidence** (`src/sook/lm/cfr.py:L214-220`)
   - **What this is:** AURC (area under the risk-coverage curve) sorts outputs by confidence and averages the error rate at each step.
   - **Problem:** A model trained on (c+1)/(K+2) prints only five values, so most outputs tie. Tied outputs stay in file order.
   - **Concrete case:** `calibration([(0.83, True), (0.83, False)])` gives AURC 0.25. The same two items in the other order give 0.75. In a simulation on data the size of f-test with three tied levels, file order instead of random order moved AURC by up to about 0.007.
   - **Fix:** Walk the sorted list in blocks of equal confidence and add `block_size / n * error_rate_at_block_end` for each block. Same number of lines.
   - **If we skip it:** Small AURC gaps between conditions may just come from tie order.

4. **Small leftovers** (lean)
   - **What this is:** Options nobody sets, a duplicate import, and a copied loop.
   - **Problem:** `corrupt(..., mix=MIX)`, `--repair-weight` and `--drafts` are never set by run.sh or the docs. evaluate.py imports `outputs_of` twice (`from sook.lm.cfr import outputs_of` and `C.outputs_of`). `Generator.sample` repeats the vLLM loop of `__call__` (chunks, LoRA request, think-tag strip).
   - **Concrete case:** A fix to the think-tag strip or the LoRA argument in `__call__` will be missed in `sample`, so the drafts would be parsed differently from eval replies.
   - **Fix:** Drop the unused options and the second import. Move the vLLM loop into one private `_vllm(texts, params)` that both methods call, and keep the greedy params as they are.
   - **If we skip it:** About 12 extra lines to read, and the two vLLM loops can drift apart.

Verdict: fix 1 first. It only changes logging, so the running job can keep going, and its answer-only NLL can be measured afterwards.
Lean: -12 lines possible.
Not checked: whether vLLM gives 4 different samples per prompt with one fixed seed (no vLLM or GPU here; `drafts-train.done` on the server shows it through `output_accuracy` and `with_failures`), and whether the token weights line up with the real Qwen3 tokenizer (the tests use a tiny BPE tokenizer).

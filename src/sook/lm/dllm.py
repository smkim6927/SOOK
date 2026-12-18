"""A diffusion LM under JustGRPO on SOOK-Real (docs/53): training data, rewards and decoding.

JustGRPO (Ni et al., ICML 2026, "The Flexibility Trap") trains a masked-diffusion LM with plain GRPO by sampling
and scoring completions in left-to-right order; at inference the model keeps its parallel sampler. We use its
public code (MIT, https://github.com/LeapLabTHU/JustGRPO at REPO_COMMIT) for rollouts, the per-token loss and the
sampler, and add only what is ours: prompts, rewards, the single-GPU loop (scripts/justgrpo_sook.py) and a decoding
backend for sook.lm.evaluate (`--backend llada`). The experiment is not reported by default (12/18 decision).

  python -m sook.lm.dllm build [--kinds rt mt] [--families 1000] -> data/processed/dllm-justgrpo/{ans,view}.jsonl

Two conditions on the same cases and the same budget of prompts:
  ans   the case with the answer instruction; reward from the answer
  view  scope-then-answer: a case with a cutoff gives a scope prompt (the rule, as `view-rule`) and the answer
        prompt on the case without its late records (cutoff line kept); a case without one gives the plain answer
        prompt. Inference: scope -> the program removes the records -> answer (evaluate --mode view-rule)
Rewards are in [-1, 1] as in JustGRPO: an answer gets 2 * (share of its outputs right) - 1 (a reply that does
not parse gets -1); a scope gets 1 when the stated rule is the case's rule, else -1.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
from random import Random

from evaluation.jtd_llm import last_json
from sook.lm import real as R
from sook.lm import view as V
from sook.lm.cfr import outputs_of

ROOT = Path(__file__).resolve().parents[3]
MODEL = "GSAI-ML/LLaDA-8B-Instruct"
REPO_URL = "https://github.com/LeapLabTHU/JustGRPO"
REPO_COMMIT = "1a2fddb5c6655597e63081c0af5ebb718a849f39"
REPO = Path(os.environ.get("SOOK_DLLM_REPO", ROOT / "external/repos/JustGRPO"))
MASK_ID = 126336  # LLaDA's [MASK]
BLOCK = 32  # semi-autoregressive block of the sampler at inference (LLaDA's default)


def rows_of(case, source, condition):
    """Training rows of one case: {"kind": "answer", "prompt", "gold"} or {"kind": "scope", "prompt", "case"}."""
    ex = R.example(case, source)
    if condition == "ans" or case["cutoff"] is None:
        return [{"id": ex["id"], "kind": "answer", "prompt": ex["prompt"], "gold": ex["gold"]}]
    rewritten = V.view_prompt(case, V.late_records(case), keep_cutoff=True)
    return [{"id": f"{ex['id']}#scope", "kind": "scope", "prompt": V.scope_prompt(case, style="rule"), "case": case},
            {"id": ex["id"], "kind": "answer", "prompt": rewritten, "gold": ex["gold"]}]


def build(real, out, kinds=("rt", "mt"), families=1000, seed=777):
    """Write ans.jsonl and view.jsonl: the same `families` training families per kind, rows shuffled."""
    out.mkdir(parents=True, exist_ok=True)
    rng, cases = Random(f"dllm/{seed}"), []
    for k in kinds:
        by = {}
        for _, c in sorted(R.load_inputs(f"{k}-train", real).items()):
            by.setdefault(c["family_id"], []).append(c)
        chosen = sorted(by)
        rng.shuffle(chosen)
        cases += [(k, c) for f in chosen[:families] for c in by[f]]
    manifest = {"kinds": list(kinds), "families_per_kind": families, "seed": seed, "files": {}}
    for condition in ("ans", "view"):
        rows = [r for k, c in cases for r in rows_of(c, k, condition)]
        Random(f"dllm/{seed}/{condition}").shuffle(rows)
        (out / f"{condition}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                                encoding="utf-8")
        manifest["files"][condition] = {"rows": len(rows), "scope": sum(r["kind"] == "scope" for r in rows)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def reward(row, text):
    """The reward of one completion for one training row (see the module text)."""
    obj = last_json(text or "")
    if row["kind"] == "scope":
        case = row["case"]
        got = R.read_rule(obj, case)
        return 1.0 if R.same_rule(got, R.read_rule(R.scope_rule(case), case)) else -1.0
    if not isinstance(obj, dict) or not isinstance(obj.get("versions"), dict):
        return -1.0
    got = outputs_of(obj)
    gold = row["gold"]
    return 2 * sum(got.get(f) == str(v) for f, v in gold.items()) / len(gold) - 1


def load_generate(repo=None):
    """LLaDA's sampler as JustGRPO ships it (utils/generate.py of the pinned commit), loaded from its file so
    that its package names do not meet ours."""
    path = Path(repo or REPO) / "utils" / "generate.py"
    if not path.exists():
        raise FileNotFoundError(f"{path}: clone {REPO_URL} at {REPO_COMMIT} there (queue step 8 does)")
    spec = importlib.util.spec_from_file_location("justgrpo_generate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.generate


def replies(model, tokenizer, texts, max_new_tokens, generate, bar=None):
    """Greedy replies of a masked-diffusion LM to rendered chat texts, one prompt at a time (the sampler takes
    one prompt per batch): gen_length = max_new_tokens rounded up to the block, one token per step."""
    import torch
    gen = -(-max_new_tokens // BLOCK) * BLOCK
    out = []
    device = next(model.parameters()).device
    for text in texts:
        ids = torch.tensor([tokenizer(text)["input_ids"]], device=device)
        with torch.inference_mode():
            x = generate(model, ids, steps=gen, gen_length=gen, block_length=BLOCK, temperature=0.0)
        out.append(tokenizer.batch_decode(x[:, ids.shape[1]:], skip_special_tokens=True)[0].strip())
        if bar is not None:
            bar.update(1)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--real", type=Path, default=ROOT / "data/processed/real")
    b.add_argument("--out", type=Path, default=ROOT / "data/processed/dllm-justgrpo")
    b.add_argument("--kinds", nargs="+", default=["rt", "mt"])
    b.add_argument("--families", type=int, default=1000, help="training families per kind")
    b.add_argument("--seed", type=int, default=777)
    args = p.parse_args(argv)
    manifest = build(args.real, args.out, tuple(args.kinds), args.families, args.seed)
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()

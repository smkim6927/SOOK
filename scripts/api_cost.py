"""Price check before scoring untrained API models through OpenRouter (docs/40).

Reads OpenRouter's public model list (no key needed), prints the models whose id contains each --find
text with their prices, and estimates what scoring the given splits would cost per --model: input tokens
from the prompts' characters (/ 3.6), output tokens --out-tokens per case (raise it for reasoning models).

  python scripts/api_cost.py --find claude gpt deepseek qwen3 llama-3.1
  python scripts/api_cost.py --model <id> <id> [--splits f-test ...] [--out-tokens 150]
"""
import argparse
import json
from pathlib import Path
import urllib.request

MODELS_URL = "https://openrouter.ai/api/v1/models"


def prompt_tokens(data, splits):
    """(cases, estimated input tokens) of the given lm splits."""
    cases = chars = 0
    for split in splits:
        for line in (data / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                cases += 1
                chars += len(json.loads(line)["prompt"])
    return cases, chars / 3.6


def cost(pricing, tokens_in, tokens_out):
    """Dollars for the token counts at OpenRouter's per-token prices (strings in the API)."""
    return tokens_in * float(pricing.get("prompt") or 0) + tokens_out * float(pricing.get("completion") or 0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--find", nargs="*", default=[])
    p.add_argument("--model", nargs="*", default=[])
    p.add_argument("--data", type=Path, default=Path("data/processed/lm"))
    p.add_argument("--splits", nargs="*")
    p.add_argument("--out-tokens", type=int, default=150)
    args = p.parse_args(argv)
    with urllib.request.urlopen(MODELS_URL, timeout=60) as r:
        models = {m["id"]: m for m in json.loads(r.read())["data"]}
    for text in args.find:
        for mid in sorted(m for m in models if text.lower() in m.lower()):
            pr = models[mid].get("pricing", {})
            print(f"{mid:60s} in ${float(pr.get('prompt') or 0) * 1e6:7.3f}/M  out ${float(pr.get('completion') or 0) * 1e6:7.3f}/M"
                  f"  ctx {models[mid].get('context_length')}")
    if args.model:
        splits = args.splits or sorted(f.stem for f in args.data.glob("*-test*.jsonl"))
        cases, tokens_in = prompt_tokens(args.data, splits)
        tokens_out = cases * args.out_tokens
        print(f"{len(splits)} splits, {cases} cases, ~{tokens_in / 1e6:.1f}M input and ~{tokens_out / 1e6:.2f}M output tokens")
        for mid in args.model:
            if mid not in models:
                print(f"{mid}: not on OpenRouter")
                continue
            print(f"{mid}: ~${cost(models[mid].get('pricing', {}), tokens_in, tokens_out):.2f}")


if __name__ == "__main__":
    main()

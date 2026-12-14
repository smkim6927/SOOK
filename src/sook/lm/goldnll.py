"""Gold-answer NLL of trained adapters on one fixed set of examples (docs/37 8.3, docs/38 H12).

Training logs compare badly across conditions: their targets differ (impact text, confidence block) and
they are measured on different batches. This scores every adapter on the same examples and the same
tokens: the gold values of the plain answer, per token (`nll`), and every answer token (`nll_all_tokens`). A preference or contrastive objective that pushes the gold
answer's probability down (likelihood displacement) shows up as a higher value than plain NLL training.

  python -m sook.lm.goldnll RUNS/lm-Qwen3-8B/*-s777 [--split dev --limit 400 --base]

Folders without an adapter are skipped. Writes --output (JSON) and prints a table.
"""
import argparse
import json
from pathlib import Path


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def value_mask(offsets, spans):
    """Per response token (EOS appended): True where it overlaps an output's value span."""
    return [any(s < b and a < e for a, b in spans.values()) for s, e in offsets] + [False]


def score(model, enc, examples, device, batch=4):
    """(mean NLL per gold-value token, mean NLL per gold-answer token incl. braces and EOS) over `examples`.

    The value-only figure is the one to compare across conditions: a model trained to continue with a
    confidence block (CFR) or to start with an impact block (SIR) puts low probability on the plain
    answer's closing brace, EOS or opening key, which says nothing about the gold values."""
    import torch
    from sook.lm import cfr as C
    from sook.lm import objectives as O
    from sook.lm import train as T
    sums = {"values": [0.0, 0], "all": [0.0, 0]}
    with torch.inference_mode():
        for start in range(0, len(examples), batch):
            part = examples[start:start + batch]
            rows = [(e["prompt"], T.response(e, "answer")) for e in part]
            _, logits, b, _ = T.logps(model, enc, rows, device)
            labels = b.labels[:, -b.keep:]
            values = labels.clone()
            for i, (e, (_, text)) in enumerate(zip(part, rows, strict=True)):
                keep = value_mask(enc.response(text)[1], C.value_spans(text, e["fields"]))
                drop = torch.tensor([not k for k in keep], device=values.device)
                values[i, -len(keep):] = values[i, -len(keep):].masked_fill(drop, -100)
            for name, lab in (("values", values), ("all", labels)):
                logps, mask = O.token_logps(logits, lab)
                sums[name][0] -= logps.sum().item()
                sums[name][1] += mask.sum().item()
    return tuple(total / max(1, count) for total, count in (sums["values"], sums["all"]))


def run(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sook.lm import train as T
    examples = read(args.data / f"{args.split}.jsonl")[:args.limit]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    enc = T.Encoder(tok)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16).to(device)
    model.eval()
    results, every = {}, {}
    if args.base:
        results["base"], every["base"] = score(model, enc, examples, device, args.batch)
        print(f"base: values {results['base']:.4f}, all tokens {every['base']:.4f}", flush=True)
    for run_dir in args.runs:
        if not (run_dir / "adapter" / "adapter_config.json").exists():
            continue
        peft = PeftModel.from_pretrained(model, run_dir / "adapter").eval()
        results[run_dir.name], every[run_dir.name] = score(peft, enc, examples, device, args.batch)
        print(f"{run_dir.name}: values {results[run_dir.name]:.4f}, all tokens {every[run_dir.name]:.4f}", flush=True)
        model = peft.unload()  # back to the plain base model for the next adapter
        if hasattr(model, "peft_config"):  # unload keeps the config attribute; drop it so the next load starts clean
            del model.peft_config
    out = {"split": args.split, "examples": len(examples), "model": args.model, "nll": results, "nll_all_tokens": every}
    if args.output:
        args.output.write_text(json.dumps(out, indent=2) + "\n")
    return out


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", type=Path, nargs="*")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--revision")
    p.add_argument("--data", type=Path, default=Path("data/processed/lm"))
    p.add_argument("--split", default="dev")
    p.add_argument("--limit", type=int, default=400)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--base", action="store_true", help="also score the model without an adapter")
    p.add_argument("--device")
    p.add_argument("--output", type=Path)
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse())

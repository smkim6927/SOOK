"""Own drafts of a trained model on the training worlds (CFR, docs/38): K sampled answers per example, the
per-output correct counts, the confidence targets (c + 1) / (K + 2) and the distinct wrong answers that
enter the failure library.

  python -m sook.lm.drafts --adapter RUNS/cad-r17-s777/adapter [--k 4 --temperature 0.7]

Writes <run>/drafts-train.jsonl next to the adapter, one record per example as it goes (a rerun keeps
finished examples), then <run>/drafts-train.done with a summary.
"""
import argparse
import json
from pathlib import Path

from sook.lm import cfr
from sook.tracking import progress


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def summary(records, examples):
    by = {e["id"]: e for e in examples}
    outputs = [(r, f) for r in records for f in by[r["id"]]["fields"]]
    k = records[0]["k"] if records else 0
    return {"examples": len(records), "k": k,
            "output_accuracy": sum(r["correct"][f] for r, f in outputs) / max(1, k * len(outputs)),
            "with_failures": sum(bool(r["failures"]) for r in records) / max(1, len(records)),
            "unparsed": sum(r["unparsed"] for r in records) / max(1, k * len(records))}


def run(args, sample=None):
    """`sample(prompts, bar)` returns K replies per prompt; by default vLLM with the adapter."""
    examples = read(args.data / f"{args.split}.jsonl")
    if args.limit:
        examples = examples[:args.limit]
    out = args.output or Path(args.adapter).parent / f"drafts-{args.split}.jsonl"
    done = {r["id"] for r in read(out)} if out.exists() else set()
    todo = [e for e in examples if e["id"] not in done]
    if todo:
        if sample is None:
            from sook.llm import Generator
            gen = Generator(args.model, args.revision, args.backend, args.max_model_len, adapter=args.adapter, seed=args.seed)
            sample = lambda prompts, bar=None: gen.sample(prompts, args.max_new_tokens, args.k, args.temperature,  # noqa: E731
                                                          seed=args.seed, bar=bar)
        with progress(len(todo), "drafts", "case") as bar, out.open("a", encoding="utf-8") as f:
            for start in range(0, len(todo), args.chunk):
                part = todo[start:start + args.chunk]
                replies = sample([e["prompt"] for e in part], bar=bar)
                for e, r in zip(part, replies, strict=True):
                    f.write(json.dumps(cfr.draft_record(e, r), ensure_ascii=False) + "\n")
                f.flush()
    records = [r for r in read(out) if r["id"] in {e["id"] for e in examples}]
    result = {**summary(records, examples), "adapter": str(args.adapter), "temperature": args.temperature}
    out.with_suffix(".done").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return result


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--revision")
    p.add_argument("--data", type=Path, default=Path("data/processed/lm"))
    p.add_argument("--split", default="train")
    p.add_argument("--output", type=Path)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--backend", choices=("auto", "vllm", "hf"), default="auto")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--limit", type=int)
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse())

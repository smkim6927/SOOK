"""Generate data, fit the CPU gate, and evaluate independent methods."""
import argparse
from collections import Counter
import json
from pathlib import Path

from baselines.selectors import BASELINES
from benchmarks.schema import read_episodes, write_episodes
from benchmarks.timelinegen.generator import generate
from benchmarks.timelinegen.validator import validate_split
from evaluation.metrics import summarize
from evaluation.runner import run_episode
from sook.models import TemporalGate
from sook.training import train

METHODS = [*BASELINES, "sook_gate", "oracle"]


def evaluate(args):
    episodes = list(read_episodes(args.data))
    validate_split(episodes)
    if not episodes or len({(e.source, e.split) for e in episodes}) != 1:
        raise ValueError("evaluation expects a single nonempty source and split per run")
    gate = TemporalGate.load(args.model) if "sook_gate" in args.methods else None
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"source": episodes[0].source, "split": episodes[0].split,
              "episodes": len(episodes), "families": len({e.family_id for e in episodes}),
              "methods": {}}
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as out:
        for method in args.methods:
            rows = [r for ep in episodes for r in run_episode(ep, method, gate)]
            summary = summarize(rows)
            report["methods"][method] = summary
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            acc = summary["evidence_accuracy"]
            print(f"{method:18} {acc['hits']:>5}/{acc['n']}  evidence ID or correct abstention")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--families", type=int, default=30)
    gen.add_argument("--seed", type=int, default=911)
    gen.add_argument("--output", type=Path, default=Path("data/processed/timelinegen"))
    fit = sub.add_parser("fit")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--seed", type=int, default=911)
    fit.add_argument("--epochs", type=int, default=18)
    score = sub.add_parser("evaluate")
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--model", type=Path, help="required if sook_gate is selected")
    score.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "generate":
        episodes = list(generate(args.families, args.seed))
        validate_split(episodes)
        for split in ("train", "dev", "test"):
            write_episodes(args.output / f"{split}.jsonl", (e for e in episodes if e.split == split))
        print("Episode counts:", dict(Counter(e.split for e in episodes)))
    elif args.command == "fit":
        model = train(read_episodes(args.data), seed=args.seed, epochs=args.epochs)
        model.save(args.output)
        print(f"Saved structured CPU gate to {args.output}")
    else:
        if "sook_gate" in args.methods and args.model is None:
            parser.error("sook_gate requires --model")
        evaluate(args)


if __name__ == "__main__":
    main()

"""Generate data, fit the CPU gate, and evaluate independent methods."""
import argparse
from collections import Counter
from pathlib import Path

from baselines.nl import NL_BASELINES
from baselines.selectors import BASELINES
from benchmarks.schema import read_episodes, write_episodes
from benchmarks.timelinegen.generator import generate
from benchmarks.timelinegen.stories import STORIES
from benchmarks.timelinegen.validator import validate_split
from evaluation.runner import evaluate_methods
from sook.models import TemporalGate
from sook.tracking import advance, progress, tracking
from sook.training import train

METHODS = [*BASELINES, "sook_gate", "oracle"]
# On notice text the structured resolver reads hidden fields: it is the structure oracle.
NL_METHODS = [*NL_BASELINES, "temporal_resolver", "oracle"]


class MissingModel(Exception):
    pass


def evaluate(args):
    episodes = list(read_episodes(args.data))
    validate_split(episodes)
    if not episodes or len({(e.source, e.split) for e in episodes}) != 1:
        raise ValueError("evaluation expects a single nonempty source and split per run")
    source, split = episodes[0].source, episodes[0].split
    args.methods = args.methods or (NL_METHODS if source.endswith("-nl") else METHODS)
    if "sook_gate" in args.methods and args.model is None:
        raise MissingModel
    gate = TemporalGate.load(args.model) if "sook_gate" in args.methods else None
    config = {"source": source, "split": split, "methods": args.methods,
              "data": str(args.data), "model": str(args.model) if args.model else None}
    with tracking(f"{source}-{split}", args.output, config) as run:
        evaluate_methods(episodes, args.methods, {"sook_gate": gate}, args.output, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--families", type=int, default=30)
    gen.add_argument("--seed", type=int, default=911)
    gen.add_argument("--output", type=Path, default=Path("data/processed/timelinegen"))
    gen.add_argument("--stories", nargs="+", choices=STORIES,
                     help="sample these story types and gaps per family (default: the fixed story)")
    gen.add_argument("--heldout-stories", nargs="+", choices=STORIES, default=[])
    gen.add_argument("--heldout-families", type=int, default=0,
                     help="extra families with held-out story types, written to heldout.jsonl")
    fit = sub.add_parser("fit")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--seed", type=int, default=911)
    fit.add_argument("--epochs", type=int, default=18)
    score = sub.add_parser("evaluate")
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--model", type=Path, help="required if sook_gate is selected")
    score.add_argument("--methods", nargs="+", choices=[*METHODS, *NL_BASELINES],
                       help="default: the structured methods, or the notice readers for -nl data")
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "generate":
        episodes = list(generate(args.families, args.seed, args.stories, args.heldout_stories,
                                 args.heldout_families))
        validate_split(episodes)
        for split in ("train", "dev", "test", "heldout")[:4 if args.heldout_families else 3]:
            write_episodes(args.output / f"{split}.jsonl", (e for e in episodes if e.split == split))
        print("Episode counts:", dict(Counter(e.split for e in episodes)))
    elif args.command == "fit":
        config = {"source": "timelinegen", "split": "train", "seed": args.seed,
                  "epochs": args.epochs, "data": str(args.data)}
        with tracking("cpu-gate-fit", args.output.parent, config) as run, \
                progress(args.epochs, "CPU gate", "epoch") as bar:
            if run is not None:
                run.define_metric("train/*", step_metric="train/epoch")

            def on_epoch(epoch, loss, learning_rate, n):
                advance(bar, loss=f"{loss:.4f}")
                if run is not None:
                    run.log({"train/epoch": epoch, "train/bce": loss,
                             "train/learning_rate": learning_rate, "train/examples_seen": epoch * n})
            model = train(read_episodes(args.data), seed=args.seed, epochs=args.epochs, on_epoch=on_epoch)
            model.save(args.output)
        print(f"Saved structured CPU gate to {args.output}")
    else:
        try:
            evaluate(args)
        except MissingModel:
            parser.error("sook_gate requires --model")


if __name__ == "__main__":
    main()

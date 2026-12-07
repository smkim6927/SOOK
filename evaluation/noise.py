"""How much field-reading error the stores tolerate: corrupt fields at rate p, then score.

A notice reader feeds the Temporal Resolver; its mistakes become wrong fields. This injects the
mistakes directly into structured TimelineGen records (gold untouched) and scores the
non-destructive resolver, the destructive latest-only store (`hard_forgetting`) and versioned
RAG. `date`: a record's effective day moves 1-7 days either way; `link`: a correction loses its
`supersedes` link; `end`: a bounded record loses its last day; `status`: a draft is read as in
force; `anchor`: an event-dated start is read as known before the event's record. The rate where the resolver falls
to a store that forgets is the reading accuracy a reader must reach.

  python -m evaluation.noise --data data/processed/timelinegen-stories/test.jsonl --output runs/noise
"""
import argparse
from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path
from random import Random

from benchmarks.schema import read_episodes
from evaluation.metrics import summarize
from evaluation.runner import run_episode

KINDS = ("date", "link", "end", "status", "anchor")
METHODS = ("temporal_resolver", "hard_forgetting", "versioned_rag")
METRICS = ("evidence_accuracy", "stateful_switching_accuracy", "bitemporal_paired_accuracy", "over_suppression")


def corrupt(record, kind, rng):
    if kind == "date":
        return replace(record, valid_from=record.valid_from + timedelta(rng.choice((-1, 1)) * rng.randint(1, 7)))
    if kind == "link":
        return replace(record, supersedes=None)
    if kind == "status":
        return replace(record, status=None)
    if kind == "anchor":
        return replace(record, anchor=None)
    return replace(record, valid_until=None)


def applies(record, kind):
    return {"date": True, "link": record.supersedes is not None, "end": record.valid_until is not None,
            "status": record.status == "draft", "anchor": record.anchor is not None}[kind]


def noisy(episode, kind, p, rng):
    records = tuple(corrupt(r, kind, rng) if applies(r, kind) and rng.random() < p else r for r in episode.records)
    return replace(episode, records=records)


def curve(episodes, rates, seeds):
    table = []
    for kind in KINDS:
        for p in rates:
            for method in METHODS:
                scores = {m: [] for m in METRICS}
                for seed in seeds:
                    rng = Random(f"noise/{kind}/{p}/{seed}")
                    rows = [row for e in episodes for row in run_episode(noisy(e, kind, p, rng), method)]
                    summary = summarize(rows)
                    for m in METRICS:
                        scores[m].append(summary[m]["rate"])
                table.append({"kind": kind, "p": p, "method": method,
                              **{m: sum(v) / len(v) for m, v in scores.items()}})
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="structured TimelineGen split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rates", type=float, nargs="+", default=[0, .05, .1, .2, .4])
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    episodes = list(read_episodes(args.data))
    table = curve(episodes, args.rates, range(args.seeds))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "noise.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print("| error | p | method | evidence | E2 switching | E4 bitemporal | over-suppression |")
    print("|---|---|---|---|---|---|---|")
    for row in table:
        print(f"| {row['kind']} | {row['p']:.2f} | {row['method']} | "
              + " | ".join(f"{row[m]:.3f}" for m in METRICS) + " |")


if __name__ == "__main__":
    main()

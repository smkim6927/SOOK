"""Ablate the CPU gate's resolver-derived features and measure what the gate still learns.

`withdrawn` and `newer_effective_count` are computed with the Temporal Resolver's own
revocation and effective-date rules, so the full gate can reproduce the resolver without
learning either rule. Each variant zeroes some features (or replaces `newer_effective_count`
with a count that ignores revocation) and is trained and scored exactly like the starter gate.

PYTHONPATH=src:. python experiments/audit/gate_ablation.py [--seed 911] [--families 30]
"""
import argparse
import json
from pathlib import Path

import sook.models as models
import sook.training as training
from benchmarks.timelinegen.generator import generate
from evaluation.metrics import summarize
from evaluation.runner import run_episode
from sook.retrieval import in_scope, matches

ORIGINAL = models.candidate_features
INDEX = {name: i for i, name in enumerate(models.FEATURES)}

VARIANTS = {
    "full": (),
    "-withdrawn": ("withdrawn",),
    "-newer_effective_count": ("newer_effective_count",),
    "-withdrawn -newer": ("withdrawn", "newer_effective_count"),
    "-withdrawn -newer -specific_competitor": ("withdrawn", "newer_effective_count", "specific_competitor"),
    "-future -expired": ("future", "expired"),
    "lexical only (bias,key,scope,relevance)": tuple(
        f for f in models.FEATURES if f not in ("bias", "key_match", "scope_match", "relevance")),
    # Keep every feature but compute the newer count without the resolver's revocation filter.
    "newer w/o revocation filter": "raw_newer",
}


def masked(drop):
    def features(records, query):
        for record, values in ORIGINAL(records, query):
            values = list(values)
            for name in drop:
                values[INDEX[name]] = 0.
            yield record, tuple(values)
    return features


def raw_newer(records, query):
    eligible = [r for r in records if matches(r, query) and in_scope(r, query) and r.applies(query.valid_at)]
    for record, values in ORIGINAL(records, query):
        values = list(values)
        values[INDEX["newer_effective_count"]] = min(4, sum(
            o.valid_from > record.valid_from and o.condition == record.condition for o in eligible))
        yield record, tuple(values)


def score(gate, episodes):
    rows = [row for ep in episodes for row in run_episode(ep, "sook_gate", gate)]
    return summarize(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=911)
    parser.add_argument("--families", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("experiments/runs/audit/gate_ablation.json"))
    args = parser.parse_args()
    episodes = list(generate(args.families, args.seed))
    train = [e for e in episodes if e.split == "train"]
    test = [e for e in episodes if e.split == "test"]
    results = {}
    keys = ("evidence_accuracy", "answer_accuracy", "suppression_leakage", "historical_recall",
            "reactivation_accuracy", "bitemporal_paired_accuracy", "abstention_accuracy")
    print(f"{'variant':42} " + " ".join(f"{k.split('_')[0][:8]:>9}" for k in keys))
    for name, drop in VARIANTS.items():
        fn = raw_newer if drop == "raw_newer" else masked(drop)
        models.candidate_features = training.candidate_features = fn
        try:
            gate = training.train(train, seed=args.seed)
            metrics = score(gate, test)
        finally:
            models.candidate_features = training.candidate_features = ORIGINAL
        results[name] = {"weights": dict(zip(models.FEATURES, gate.weights)), "test": metrics}
        print(f"{name:42} " + " ".join(f"{metrics[k]['hits']:>4}/{metrics[k]['n']:<4}" for k in keys))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Notice-level reading accuracy: how often a reader recovers each field and each correction link.

Query accuracy hides which reading error caused a miss, and one wrong effective day can flip
several queries. Here every notice of an episode is read once with the whole episode visible and
compared field by field with the hidden gold fields. Only notices on the asked subject and
relation are scored: the rule readers find the relation by the asked one, and notices on other
keys never reach the Resolver's answer.

  python -m evaluation.fields --data data/processed/timelinegen-stories-nl/test-discourse.jsonl
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from baselines.nl import READERS, blind
from benchmarks.schema import read_episodes

FIELDS = ("subject", "relation", "value", "valid_from", "valid_until", "condition", "status", "anchor")


def field_scores(episodes, rebuild):
    """`rebuild(blind records, query)` returns the records it could read, with fields filled in."""
    hits, n, exact, dropped = Counter(), 0, 0, 0
    tp = fp = fn = 0
    for episode in episodes:
        query = episode.probes[0].query
        read = {r.memory_id: r for r in rebuild([blind(r) for r in episode.records], query)}
        for gold in (r for r in episode.records if (r.subject, r.relation) == (query.subject, query.relation)):
            n += 1
            got = read.get(gold.memory_id)
            if got is None:
                dropped += 1
                fn += gold.supersedes is not None
                continue
            right = {f: getattr(got, f) == getattr(gold, f) for f in FIELDS}
            hits.update(f for f, ok in right.items() if ok)
            if got.supersedes is not None:
                tp += got.supersedes == gold.supersedes
                fp += got.supersedes != gold.supersedes
            fn += gold.supersedes is not None and got.supersedes != gold.supersedes
            exact += all(right.values()) and got.supersedes == gold.supersedes
    return {"notices": n, "exact": exact / n, "dropped": dropped / n, **{f: hits[f] / n for f in FIELDS},
            "link_precision": tp / (tp + fp) if tp + fp else None, "link_recall": tp / (tp + fn) if tp + fn else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--readers", nargs="+", choices=list(READERS), default=list(READERS))
    args = parser.parse_args()
    for path in args.data:
        episodes = list(read_episodes(path))
        for name in args.readers:
            scores = field_scores(episodes, READERS[name])
            print(path.stem, name, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in scores.items()}))


if __name__ == "__main__":
    main()

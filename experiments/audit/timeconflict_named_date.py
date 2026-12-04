"""Re-score TimeConflict "before" probes with the date the question names instead of the adapter anchor.

The adapter picks `valid_at` inside the gold interval, so any valid-time reader is correct by
construction. For before-questions that start "In [Month] YYYY,", this script moves `valid_at`
to the first, middle and last day of the named span and re-runs the structured selectors.

PYTHONPATH=src:. python experiments/audit/timeconflict_named_date.py
"""
from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path

from benchmarks.adapters.timeconflict import named_span
from benchmarks.schema import read_episodes
from evaluation.runner import run_episode
from sook.models import TemporalGate

METHODS = ("versioned_rag", "temporal_resolver", "sook_gate")
DATA = Path("data/processed/timeconflict")
OUTPUT = Path("experiments/runs/audit/timeconflict_named_date.json")


def main():
    gate = TemporalGate.load("experiments/runs/starter/gate.json")
    report = {}
    for version in ("factual", "fictional"):
        counts = {}
        n = 0
        for ep in read_episodes(DATA / f"{version}.jsonl"):
            before = ep.probes[0]
            span = named_span(before.query.text)
            if span is None:
                continue
            n += 1
            start, end = span
            last = end - timedelta(days=1)
            for where, day in (("anchor", before.query.valid_at), ("named_start", start),
                               ("named_mid", start + (last - start) // 2), ("named_end", last)):
                probe = replace(before, query=replace(before.query, valid_at=day), valid_time_pair=None)
                single = replace(ep, probes=(probe,))
                for method in METHODS:
                    row = next(run_episode(single, method, gate))
                    c = counts.setdefault(f"{method}/{where}", {"correct": 0, "abstain": 0, "picked_after": 0})
                    c["correct"] += row["evidence_correct"]
                    c["abstain"] += row["selected"] is None
                    c["picked_after"] += row["selected"] is not None and not row["evidence_correct"]
        report[version] = {"before_questions_with_named_date": n, **counts}
        print(f"\n== {version}: {n} before-questions name a month/year")
        print(f"{'method/valid_at':32} {'correct':>9} {'abstain':>9} {'after':>9}")
        for key, c in counts.items():
            print(f"{key:32} {c['correct']:>9} {c['abstain']:>9} {c['picked_after']:>9}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

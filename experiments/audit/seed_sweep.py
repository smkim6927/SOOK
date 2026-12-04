"""Repeat the starter over seeds and family counts, and measure per-episode variance.

If every family of the same correction condition yields the same per-episode trace, the
effective sample is two worlds (early/late correction), not the number of test episodes.

PYTHONPATH=src:. python experiments/audit/seed_sweep.py
"""
from collections import defaultdict
import json
from pathlib import Path

from baselines.selectors import BASELINES
from benchmarks.timelinegen.generator import generate
from evaluation.metrics import summarize
from evaluation.runner import run_episode
from sook.training import train

METHODS = [*BASELINES, "sook_gate"]
OUTPUT = Path("experiments/runs/audit/seed_sweep.json")


def main():
    report = {}
    print(f"{'seed':>5} {'fam':>4} {'test ep':>7} " + " ".join(f"{m[:10]:>11}" for m in METHODS))
    for families in (30, 50):
        for seed in (911, 777, 1, 2, 3, 42, 2024):
            episodes = list(generate(families, seed))
            gate = train([e for e in episodes if e.split == "train"], seed=seed)
            test = [e for e in episodes if e.split == "test"]
            row, traces = {}, defaultdict(set)
            for method in METHODS:
                rows = []
                for ep in test:
                    ep_rows = list(run_episode(ep, method, gate))
                    rows += ep_rows
                    # Pattern of per-query correctness, keyed by the correction condition.
                    traces[method, ep.episode_id.rsplit("-", 1)[1]].add(
                        tuple(r["evidence_correct"] for r in ep_rows))
                acc = summarize(rows)["evidence_accuracy"]
                row[method] = acc
            distinct = {f"{m}/{world}": len(p) for (m, world), p in traces.items()}
            report[f"{seed}/{families}"] = {"evidence": row, "distinct_traces": distinct,
                                            "gate_weights": gate.weights}
            print(f"{seed:>5} {families:>4} {len(test):>7} " +
                  " ".join(f"{row[m]['hits']:>5}/{row[m]['n']:<5}" for m in METHODS))
    print("max distinct per-episode correctness patterns within one world type, any method/seed:",
          max(n for r in report.values() for n in r["distinct_traces"].values()))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

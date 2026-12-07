"""One markdown table from every metrics.json (and fields.json) under a runs folder.

  python -m evaluation.summary experiments/runs/nl > experiments/nl/results.md
"""
import argparse
import json
from pathlib import Path

METRICS = (("evidence_accuracy", "evidence"), ("stateful_switching_accuracy", "E2"),
           ("bitemporal_paired_accuracy", "E4"), ("over_suppression", "over-supp."),
           ("factor:link", "link"), ("factor:status", "status"), ("factor:anchor", "anchor"))
FIELDS = (("exact", "fields exact"), ("valid_from", "effective"), ("link_recall", "link recall"))


def cell(score):
    if score is None or score.get("n", 0) == 0:
        return "–"
    return f"{score['rate']:.3f} ({score['hits']}/{score['n']})"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    print("| run | method | " + " | ".join(n for _, n in METRICS) + " | " + " | ".join(n for _, n in FIELDS) + " |")
    print("|---" * (2 + len(METRICS) + len(FIELDS)) + "|")
    for path in sorted(args.runs.rglob("metrics.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        methods = report.get("methods", {})
        fields = path.parent / "fields.json"
        field_scores = json.loads(fields.read_text(encoding="utf-8")) if fields.exists() else {}
        for method, scores in methods.items():
            if not isinstance(scores, dict) or "evidence_accuracy" not in scores:
                continue
            extra = [f"{field_scores[k]:.3f}" if isinstance(field_scores.get(k), float) else "–" for k, _ in FIELDS]
            print(f"| {path.parent.relative_to(args.runs)} | {method} | "
                  + " | ".join(cell(scores.get(k)) for k, _ in METRICS) + " | " + " | ".join(extra) + " |")


if __name__ == "__main__":
    main()

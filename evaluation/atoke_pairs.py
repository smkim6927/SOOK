"""AToKe pair reanalysis of archived public-benchmark predictions (CPU, no model).

  python -m evaluation.atoke_pairs experiments/runs/bench/Qwen3-8B [--methods full rag mem_latest ...]

AToKe asks, for each edit, an updated question (gold: the new value) and a historical question
about the same fact at the earlier time (gold: the old value). Each answer is classified with the
benchmark's deterministic rule matcher (evaluation/overnight/scoring.py) against its own gold and
against its sibling's gold:

  correct   matches its own gold
  swapped   matches the sibling's gold instead: on a historical question the new value (recency),
            on an updated question the old value (staleness)
  abstain   a refusal
  other     anything else; undecided when the rule matcher cannot decide

Pair outcomes per edit: both right, recency only (historical answered with the new value while the
updated one is right: the latest value overwrote the past), staleness only, and the rest. Rates
have 95% case-bootstrap intervals. Writes nothing; prints a markdown table.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from evaluation.joint_metrics import cluster_bootstrap
from evaluation.overnight import scoring


def classify(row, sibling_gold):
    if scoring.abstains(scoring.final_answer(row["prediction"])):
        return "abstain"
    own, _ = scoring.deterministic(row)
    if own:
        return "correct"
    other, _ = scoring.deterministic({**row, "gold": sibling_gold})
    if other:
        return "swapped"
    return "undecided" if own is None else "other"


def pairs(rows):
    """{(case, edit): {"historical": row, "updated": row}} for AToKe rows."""
    out = defaultdict(dict)
    for r in rows:
        case, edit, phase = r["query"].rsplit("/", 2)
        out[(case, edit)][phase] = r
    return {k: v for k, v in out.items() if {"historical", "updated"} <= set(v)}


def analyse(rows):
    found = []
    for (case, edit), p in pairs(rows).items():
        h = classify(p["historical"], p["updated"]["gold"])
        u = classify(p["updated"], p["historical"]["gold"])
        found.append({"family": case, "historical": h, "updated": u})
    rate = lambda s, f: sum(f(r) for r in s) / len(s) if s else None  # noqa: E731
    stats = {
        "historical_correct": lambda r: r["historical"] == "correct",
        "recency": lambda r: r["historical"] == "swapped",
        "updated_correct": lambda r: r["updated"] == "correct",
        "staleness": lambda r: r["updated"] == "swapped",
        "both_correct": lambda r: r["historical"] == r["updated"] == "correct",
        "recency_only": lambda r: r["historical"] == "swapped" and r["updated"] == "correct",
        "staleness_only": lambda r: r["updated"] == "swapped" and r["historical"] == "correct",
        "abstain_any": lambda r: "abstain" in (r["historical"], r["updated"]),
    }
    out = {"pairs": len(found), "classes": {p: dict(Counter(r[p] for r in found)) for p in ("historical", "updated")}}
    for name, f in stats.items():
        value = rate(found, f)
        ci = cluster_bootstrap(found, lambda s, f=f: rate(s, f), unit="family", draws=1000) if len(found) > 1 else None
        out[name] = {"rate": value, "ci": ci}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run", type=Path, help="a bench run folder holding atoke/<method>/predictions.jsonl")
    p.add_argument("--methods", nargs="*")
    args = p.parse_args(argv)
    cols = ("historical_correct", "recency", "updated_correct", "staleness", "both_correct", "recency_only",
            "staleness_only", "abstain_any")
    print("| method | pairs | " + " | ".join(cols) + " |")
    print("|---|---:|" + "---:|" * len(cols))
    for path in sorted((args.run / "atoke").glob("*/predictions.jsonl")):
        method = path.parent.name
        if args.methods and method not in args.methods:
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        res = analyse(rows)
        cell = lambda c: "-" if c["rate"] is None else (  # noqa: E731
            f"{100 * c['rate']:.1f}" + (f" [{100 * c['ci'][0]:.1f}, {100 * c['ci'][1]:.1f}]" if c["ci"] else ""))
        print(f"| {method} | {res['pairs']} | " + " | ".join(cell(res[c]) for c in cols) + " |")


if __name__ == "__main__":
    main()

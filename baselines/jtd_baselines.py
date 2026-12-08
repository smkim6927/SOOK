"""Deterministic diagnostic baselines for SOOK-JTD: each ablates one part of the resolver's rule,
so the levels and factors where it fails show what that part is needed for.

  oracle          the full resolver (must score 100%, TCVR 0)
  latest_version  recency bias: each rule's newest existing version, no anchors, no clauses
  single_anchor   one date for all rules (the latest known event), clauses kept
  independent     correct anchor per rule, but no transitional, exemption or lenity clauses
                  (ignores inter-rule dependencies and exceptions)
  as_of_now       ignores the question's cutoff (observation time); propagation compares every
                  record with and without the correction
  stale           ignores correction records
  first_event     checks only the first event a transitional clause lists: insensitive to the other
                  k - 2 conditions of an order-k clause, so in the controlled order sweep its
                  accuracy falls with k on near misses while clause-blind heuristics stay flat

Confidence (for calibration only) uses the case structure, never gold: 1 / (1 + number of case
features the method ignores), counting rules for latest_version, extra anchor events for
single_anchor, clauses for independent, records after the cutoff for as_of_now and corrections
for stale.

  python -m baselines.jtd_baselines --data data/processed/jtd --splits test_iid test_heldout
"""
import argparse
import json
from pathlib import Path

from benchmarks.joint_dependency.resolver import day, propagation, resolve
from evaluation.joint_metrics import by_factor, score_all, summarize

METHODS = {"oracle": {}, "latest_version": {"latest": True, "clauses": False}, "single_anchor": {"anchor": "latest"},
           "independent": {"clauses": False}, "as_of_now": {"cutoff": False}, "stale": {"corrections": False},
           "first_event": {"partial": True}}


def ignored(case, method):
    data = case["input"]
    cut = day(data["question"]["known_at"])
    clauses = sum(v["clause"] is not None for r in data["rules"] for v in r["versions"]) + sum(
        r["lenity"] is not None for r in data["rules"])
    later = 0 if cut is None else sum(day(x) > cut for x in [e["recorded"] for e in data["events"]]
                                      + [v["promulgated"] for r in data["rules"] for v in r["versions"]]
                                      + [c["recorded"] for c in data["corrections"]])
    return {"oracle": 0, "latest_version": len(data["rules"]), "single_anchor": len({r["anchor"] for r in data["rules"]}) - 1,
            "independent": clauses, "as_of_now": later, "stale": len(data["corrections"]),
            "first_event": sum(max(len(v["clause"]["events"]) - 1, 0) for r in data["rules"] for v in r["versions"]
                               if v["clause"] and v["clause"]["type"] == "transitional")}[method]


def predict(case, method):
    data, options = case["input"], dict(METHODS[method])
    cutoff = options.pop("cutoff", True)
    known_at = data["question"]["known_at"] if cutoff else None
    res = resolve(data, known_at, **options)
    return {"anchors": res["anchors"], "versions": res["versions"], "decisions": res["decisions"],
            "propagation": propagation(data, data["question"]["known_at"], cutoff=cutoff, **options),
            "evidence": res["evidence"], "confidence": 1 / (1 + ignored(case, method))}


def read(paths):
    cases = []
    for path in paths:
        with Path(path).open(encoding="utf-8") as src:
            cases += [json.loads(line) for line in src if line.strip()]
    return cases


def pct(score):
    return "-" if score["rate"] is None else f"{100 * score['rate']:.1f}"


def tables(cases, methods=tuple(METHODS)):
    rows = {m: score_all(cases, {c["case_id"]: predict(c, m) for c in cases}) for m in methods}
    lines = ["| method | version acc | JVA | decision acc | joint EM | TCVR | prop F1 | evidence F1 | TCC change | "
             "TCC no-change | Brier | ECE(10) | AURC |", "|" + "---|" * 13]
    for m in methods:
        s = summarize(rows[m])
        f1 = lambda x: "-" if x["f1"] is None else f"{100 * x['f1']:.1f}"  # noqa: E731
        c = s["calibration"]
        lines.append(f"| {m} | {pct(s['version_accuracy'])} | {pct(s['jva'])} | {pct(s['decision_accuracy'])} | "
                     f"{pct(s['joint'])} | {pct(s['tcvr'])} | {f1(s['propagation'])} | {f1(s['evidence'])} | "
                     f"{pct(s['tcc_change'])} | {pct(s['tcc_no_change'])} | {c['brier']:.3f} | {c['ece']:.3f} | {c['aurc']:.3f} |")
    status = lambda r: r["factors"].get("compound") and f"k{r['factors']['order']} {r['factors']['compound']}"  # noqa: E731
    for factor, label in (("level", "level"), ("order", "interaction order k"),
                          (status, "k and compound-clause status (fires / near miss; cases where it is defined)")):
        values = list(by_factor(rows[methods[0]], factor))
        if not values:
            continue
        lines += ["", f"Joint exact match (%) by {label}", "",
                  "| method | " + " | ".join(str(v) for v in values) + " |", "|" + "---|" * (len(values) + 1)]
        counts = by_factor(rows[methods[0]], factor)
        lines.append("| cases | " + " | ".join(str(counts[v]["n"]) for v in values) + " |")
        for m in methods:
            groups = by_factor(rows[m], factor)
            lines.append(f"| {m} | " + " | ".join(pct(groups[v]) for v in values) + " |")
    return "\n".join(lines), rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/processed/jtd"))
    parser.add_argument("--splits", nargs="+", default=["test_iid", "test_heldout"])
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    parser.add_argument("--output", type=Path, help="also write the summaries as JSON")
    args = parser.parse_args(argv)
    cases = read(args.data / f"{s}.jsonl" for s in args.splits)
    text, rows = tables(cases, tuple(args.methods))
    print(f"{len(cases)} cases from {', '.join(args.splits)}\n\n{text}")
    if args.output:
        args.output.write_text(json.dumps({m: summarize(r) for m, r in rows.items()}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

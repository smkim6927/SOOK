"""Compare two methods family by family: exact sign-flip test and family cluster bootstrap.

Queries inside a family are strongly correlated (rule-based methods repeat one correctness
pattern per story type), so the family is the unit. Each method's accuracy is computed per
family, the differences are tested with an exact paired sign-flip permutation test (Monte Carlo
above 20 families), and a percentile bootstrap over families gives the 95% interval.

Two estimands are reported and must not be mixed: `delta` (case-macro: mean over families of the
per-family difference; the sign-flip test is on these) and `delta_micro` (question-micro: pooled
difference over all units, the estimand of a plain accuracy table), each with its own family
bootstrap interval. Both methods must cover exactly the same (family, unit) keys, and the same
reference answers where rows carry `gold` or `gold_hash`. `holm` adjusts a family of p-values.

  python -m evaluation.compare --a runs/x/predictions.jsonl:paired_sft \
      --b runs/x/predictions.jsonl:versioned_rag [--factor link | --unit switch]
"""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean, quantiles


def _units(path, method, factor=None, unit="query", field="evidence_correct"):
    """(family, unit) -> unit score, and (family, unit) -> reference fingerprint (or None).
    A query unit may carry a continuous score (e.g. token F1); a joint unit (switch, pair,
    contrast) counts only if every member is correct, so it needs boolean members."""
    if factor and unit != "query":
        raise ValueError("a factor selects queries, so it cannot be combined with switch or pair units")
    members, refs = defaultdict(list), {}
    with Path(path).open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            if row["method"] != method or (factor and row.get("factor") != factor):
                continue
            if unit == "query":
                key = row["family"], row["query"]
            elif unit == "contrast":
                if row.get("contrast") is None:
                    continue
                key = row["family"], row["contrast"]
            elif row[unit] is not None:
                key = row["family"], (row["episode"], row[unit])
            else:
                continue
            if row[field] is None:
                raise ValueError(f"{method}: no {field} for {key} (unscored rows cannot be compared)")
            members[key].append(row[field])
            gold = row.get("gold_hash", row.get("gold"))
            refs[key, row["query"]] = None if gold is None else json.dumps(gold, sort_keys=True)
    if not members:
        raise ValueError(f"no rows for {method} in {path}" + (f" with factor {factor}" if factor else ""))
    scores = {}
    for key, values in members.items():
        if unit == "query" and len(values) == 1:
            scores[key] = float(values[0])
        elif all(isinstance(v, bool) for v in values):
            scores[key] = float(all(values))
        else:
            raise ValueError(f"joint units need boolean {field}, got {values[:3]}")
    return scores, refs


def family_accuracy(path, method, factor=None, unit="query", field="evidence_correct"):
    """Per family, the mean unit score. `unit` is a query, or a whole switching triplet
    (`switch`: three independent queries all correct — for selectors without state between
    queries this is a triplet consistency score, not a stateful transition), bitemporal pair
    (`pair`, E4) or matched-world probe pair (`contrast`: the same probe in both worlds) that
    counts only if every query in it is correct."""
    scores, _ = _units(path, method, factor, unit, field)
    totals, counts = defaultdict(float), defaultdict(int)
    for (family, _), value in scores.items():
        totals[family] += value
        counts[family] += 1
    return {family: totals[family] / counts[family] for family in counts}, dict(counts)


def holm(pvalues):
    """Holm (1979) step-down adjusted p-values for a dict {name: p}."""
    adjusted, running = {}, 0.
    for rank, name in enumerate(sorted(pvalues, key=pvalues.get)):
        running = max(running, min(1., (len(pvalues) - rank) * pvalues[name]))
        adjusted[name] = running
    return adjusted


def noninferior(result, margin):
    """True when the lower 95% bound of the case-macro delta is above -margin (one-sided 2.5%)."""
    return result["ci95"][0] > -margin


def sign_flip_p(differences, *, draws=100_000, seed=911):
    """Two-sided p of the mean difference under random sign flips (exact up to 20 families)."""
    observed = abs(mean(differences))
    exact = len(differences) <= 20
    if exact:
        flips = list(product((1, -1), repeat=len(differences)))
        extreme = sum(abs(mean(s * d for s, d in zip(signs, differences))) >= observed - 1e-12 for signs in flips)
        return extreme / len(flips)
    import numpy as np
    rng, values, extreme = np.random.default_rng(seed), np.asarray(differences, dtype=float), 0
    for start in range(0, draws, 10_000):
        signs = rng.choice((-1., 1.), size=(min(10_000, draws - start), len(values)))
        extreme += int((np.abs((signs * values).mean(axis=1)) >= observed - 1e-12).sum())
    # Monte Carlo counts the observed signs as one draw, so p is never 0 (Phipson & Smyth 2010).
    return (extreme + 1) / (draws + 1)


def bootstrap_interval(differences, *, draws=10_000, seed=911):
    rng = Random(seed)
    sampled = [mean(rng.choices(differences, k=len(differences))) for _ in range(draws)]
    cuts = quantiles(sampled, n=40, method="inclusive")
    return cuts[0], cuts[-1]


def compare(a, b, factor=None, *, unit="query", seed=911, field="evidence_correct"):
    """`a` and `b` are (predictions path, method name)."""
    units_a, refs_a = _units(*a, factor, unit, field)
    units_b, refs_b = _units(*b, factor, unit, field)
    if units_a.keys() != units_b.keys():
        raise ValueError("both methods must cover exactly the same (family, unit) keys")
    if any(refs_a[k] != refs_b[k] for k in refs_a if k in refs_b) or refs_a.keys() != refs_b.keys():
        raise ValueError("the methods were scored against different questions or reference answers")
    sums = defaultdict(lambda: [0., 0., 0])
    for (family, _), value in units_a.items():
        sums[family][0] += value
        sums[family][1] += units_b[family, _]
        sums[family][2] += 1
    families = sorted(sums)
    differences = [(sums[f][0] - sums[f][1]) / sums[f][2] for f in families]
    low, high = bootstrap_interval(differences, seed=seed)
    rng = Random(seed)
    pooled = [(sums[f][0] - sums[f][1], sums[f][2]) for f in families]
    draws = sorted(sum(d for d, _ in s) / sum(n for _, n in s)
                   for s in (rng.choices(pooled, k=len(pooled)) for _ in range(10_000)))
    total = sum(n for _, n in pooled)
    return {"a": f"{a[1]} ({a[0]})", "b": f"{b[1]} ({b[0]})", "factor": factor, "unit": unit, "field": field,
            "families": len(families), "units": total,
            "mean_a": mean(sums[f][0] / sums[f][2] for f in families),
            "mean_b": mean(sums[f][1] / sums[f][2] for f in families),
            "delta": mean(differences), "ci95": [low, high], "sign_flip_p": sign_flip_p(differences, seed=seed),
            "micro_a": sum(sums[f][0] for f in families) / total, "micro_b": sum(sums[f][1] for f in families) / total,
            "delta_micro": sum(d for d, _ in pooled) / total, "ci95_micro": [draws[249], draws[9749]],
            "a_better": sum(d > 0 for d in differences), "b_better": sum(d < 0 for d in differences),
            "by_family": {f: {"a": sums[f][0] / sums[f][2], "b": sums[f][1] / sums[f][2], "queries": sums[f][2]}
                          for f in families}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    spec = lambda text: tuple(text.rsplit(":", 1))  # noqa: E731
    parser.add_argument("--a", type=spec, required=True, help="predictions.jsonl:method")
    parser.add_argument("--b", type=spec, required=True, help="predictions.jsonl:method")
    parser.add_argument("--factor", help="score only queries with this deciding factor")
    parser.add_argument("--unit", choices=("query", "switch", "pair", "contrast"), default="query",
                        help="switch: E3 triplets (= E2 without state), pair: E4 pairs, contrast: one probe in both "
                             "matched worlds; each counts only if wholly correct")
    parser.add_argument("--seed", type=int, default=911)
    parser.add_argument("--output", type=Path, help="also write the full JSON here")
    args = parser.parse_args()
    result = compare(args.a, args.b, args.factor, unit=args.unit, seed=args.seed)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    low, high = result["ci95"]
    print(f"{args.a[1]} - {args.b[1]}: {result['delta']:+.3f} [{low:+.3f}, {high:+.3f}] over "
          f"{result['families']} families ({result['units']} {args.unit} units), sign-flip p={result['sign_flip_p']:.2g}, "
          f"better in {result['a_better']}/{result['b_better']} families")


if __name__ == "__main__":
    main()

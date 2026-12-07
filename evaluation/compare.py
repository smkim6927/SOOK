"""Compare two methods family by family: exact sign-flip test and family cluster bootstrap.

Queries inside a family are strongly correlated (rule-based methods repeat one correctness
pattern per story type), so the family is the unit. Each method's accuracy is computed per
family, the differences are tested with an exact paired sign-flip permutation test (Monte Carlo
above 20 families), and a percentile bootstrap over families gives the 95% interval.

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


def family_accuracy(path, method, factor=None, unit="query", field="evidence_correct"):
    """Per family, the share of units answered correctly. `unit` is a query, or a whole
    switching triplet (`switch`, E3; equal to E2 for selectors without state between queries),
    bitemporal pair (`pair`, E4) or matched-world probe pair
    (`contrast`: the same probe in both worlds) that counts only if every query in it is correct.
    `field` names the row's correctness flag (bench_qa uses its deterministic `match`)."""
    if factor and unit != "query":
        raise ValueError("a factor selects queries, so it cannot be combined with switch or pair units")
    units = defaultdict(list)
    with Path(path).open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            if row["method"] != method or (factor and row.get("factor") != factor):
                continue
            if unit == "query":
                units[row["family"], row["query"]].append(row[field])
            elif unit == "contrast":
                if row.get("contrast") is not None:
                    units[row["family"], row["contrast"]].append(row[field])
            elif row[unit] is not None:
                units[row["family"], (row["episode"], row[unit])].append(row[field])
    hits, counts = defaultdict(int), defaultdict(int)
    for (family, _), correct in units.items():
        counts[family] += 1
        hits[family] += all(correct)
    if not counts:
        raise ValueError(f"no rows for {method} in {path}" + (f" with factor {factor}" if factor else ""))
    return {family: hits[family] / counts[family] for family in counts}, dict(counts)


def sign_flip_p(differences, *, draws=100_000, seed=911):
    """Two-sided p of the mean difference under random sign flips (exact up to 20 families)."""
    observed = abs(mean(differences))
    exact = len(differences) <= 20
    if exact:
        flips = list(product((1, -1), repeat=len(differences)))
    else:
        rng = Random(seed)
        flips = [[rng.choice((1, -1)) for _ in differences] for _ in range(draws)]
    extreme = sum(abs(mean(s * d for s, d in zip(signs, differences))) >= observed - 1e-12 for signs in flips)
    # Monte Carlo counts the observed signs as one draw, so p is never 0 (Phipson & Smyth 2010).
    return extreme / len(flips) if exact else (extreme + 1) / (len(flips) + 1)


def bootstrap_interval(differences, *, draws=10_000, seed=911):
    rng = Random(seed)
    sampled = [mean(rng.choices(differences, k=len(differences))) for _ in range(draws)]
    cuts = quantiles(sampled, n=40, method="inclusive")
    return cuts[0], cuts[-1]


def compare(a, b, factor=None, *, unit="query", seed=911, field="evidence_correct"):
    """`a` and `b` are (predictions path, method name)."""
    acc_a, n_a = family_accuracy(*a, factor, unit, field)
    acc_b, n_b = family_accuracy(*b, factor, unit, field)
    if acc_a.keys() != acc_b.keys() or n_a != n_b:
        raise ValueError("both methods must cover the same families with the same queries")
    families = sorted(acc_a)
    differences = [acc_a[f] - acc_b[f] for f in families]
    low, high = bootstrap_interval(differences, seed=seed)
    return {"a": f"{a[1]} ({a[0]})", "b": f"{b[1]} ({b[0]})", "factor": factor, "unit": unit,
            "families": len(families), "units": sum(n_a.values()), "mean_a": mean(acc_a.values()), "mean_b": mean(acc_b.values()),
            "delta": mean(differences), "ci95": [low, high], "sign_flip_p": sign_flip_p(differences, seed=seed),
            "a_better": sum(d > 0 for d in differences), "b_better": sum(d < 0 for d in differences),
            "by_family": {f: {"a": acc_a[f], "b": acc_b[f], "queries": n_a[f]} for f in families}}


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

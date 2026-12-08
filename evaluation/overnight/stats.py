"""Case-clustered intervals, paired case-macro contrasts and a single 25-test Holm family."""

from collections import defaultdict
import csv
from itertools import product

import numpy as np

from evaluation.compare import holm  # noqa: F401  (one implementation for every report)
from . import common as io


def interval(groups):
    if not groups:
        return {"hits": 0, "n": 0, "cases": 0, "rate": None, "ci95": None}
    counts = np.array([[sum(v), len(v)] for _, v in sorted(groups.items())])
    hits, n = map(int, counts.sum(axis=0))
    rng = np.random.default_rng(io.SEED)
    draws = []
    for _ in range(20):
        samples = counts[rng.integers(len(counts), size=(500, len(counts)))].sum(axis=1)
        draws.extend(samples[:, 0] / samples[:, 1])
    return {
        "hits": hits,
        "n": n,
        "cases": len(groups),
        "rate": hits / n,
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def metrics(rows):
    groups = defaultdict(lambda: defaultdict(list))
    pairs = defaultdict(dict)
    for r in rows:
        case, hit = r["family"], r["answer_correct"]
        groups["all"][case].append(hit)
        groups["kind/" + r["kind"]][case].append(hit)
        groups["explicit_abstention_rate"][case].append(r["explicit_abstention"])
        subgroup = "answerable" if r["answerable"] else "abstention"
        groups[subgroup][case].append(hit)
        groups[subgroup + "/explicit_abstention_rate"][case].append(r["explicit_abstention"])
        if r["kind"].startswith("AToKe-"):
            prefix, role = r["query"].rsplit("/", 1)
            if role not in ("historical", "updated") or role in pairs[case, prefix]:
                raise ValueError("Invalid temporal pair")
            pairs[case, prefix][role] = hit
            groups[role][case].append(hit)
    for (case, _), pair in pairs.items():
        if set(pair) != {"historical", "updated"}:
            raise ValueError("Incomplete AToKe edit pair")
        groups["paired_temporal"][case].append(all(pair.values()))
    for field in ("answerable", "abstention", "historical", "updated", "paired_temporal"):
        groups[field]
    return {k: interval(group) for k, group in sorted(groups.items())}


def compare(a, b):
    if a.keys() != b.keys():
        raise ValueError("Unmatched question IDs")
    by_case = defaultdict(list)
    for key in sorted(a):
        by_case[key[0]].append(int(a[key]["answer_correct"]) - int(b[key]["answer_correct"]))
    delta = np.array([np.mean(v) for v in by_case.values()])
    ci = interval({i: [d] for i, d in enumerate(delta)})["ci95"]
    # Question-micro estimand (what the accuracy tables report), with its own case bootstrap.
    pooled = np.array([[sum(v), len(v)] for v in by_case.values()], dtype=float)
    rng = np.random.default_rng(io.SEED)
    picks = pooled[rng.integers(len(pooled), size=(10_000, len(pooled)))].sum(axis=1)
    micro_ci = np.quantile(picks[:, 0] / picks[:, 1], [0.025, 0.975]).tolist()
    nonzero = delta[delta != 0]
    threshold = abs(nonzero.sum()) - 1e-10
    if len(nonzero) <= 20:
        extreme = sum(
            abs(sum(s * d for s, d in zip(signs, nonzero))) >= threshold
            for signs in product((-1, 1), repeat=len(nonzero))
        )
        p = float(extreme / (2 ** len(nonzero)))
    else:
        rng = np.random.default_rng(io.SEED)
        extreme = 0
        for _ in range(100):
            signs = 2 * rng.integers(2, size=(1000, len(nonzero)), dtype=np.int8) - 1
            extreme += int((abs((signs * nonzero).sum(axis=1)) >= threshold).sum())
        p = (extreme + 1) / 100001
    return {
        "delta": float(delta.mean()),
        "ci95": ci,
        "delta_micro": float(pooled[:, 0].sum() / pooled[:, 1].sum()),
        "ci95_micro": micro_ci,
        "sign_flip_p": p,
        "cases_better": int(sum(delta > 0)),
        "cases_worse": int(sum(delta < 0)),
    }


def summarize(args):
    results, comparisons, audits = {}, [], {}
    for d in io.COUNTS:
        root = args.output / "p0" / d
        conf = io.read(root / "manifest.json")
        cells = {}
        for m in io.METHODS:
            raw = args.archive / d / m / "predictions.jsonl"
            if conf["archive_hashes"][m] != io.file_hash(raw):
                raise ValueError("Archive differs from run manifest")
            original = io.indexed(io.lines(raw))
            rows = io.indexed(io.lines(root / (m + ".jsonl")))
            if rows.keys() != original.keys() or len(rows) != io.COUNTS[d]:
                raise ValueError("Incomplete corrected scores")
            for k, r in rows.items():
                old = original[k]
                if r["input_hash"] != io.digest([old["question"], old["gold"], old["prediction"]]):
                    raise ValueError("Score input differs from original")
            cells[m] = rows
            results[d, m] = metrics(list(rows.values()))
            audits[d, m] = {
                "original_true_corrected_false": sum(
                    original[k]["judge"] and not r["answer_correct"] for k, r in rows.items()
                ),
                "original_false_corrected_true": sum(
                    not original[k]["judge"] and r["answer_correct"] for k, r in rows.items()
                ),
                "original_positive_on_answerable_refusal": sum(
                    original[k]["judge"] and r["answerable"] and r["rule"] == "refusal" for k, r in rows.items()
                ),
                "semantic_calls": sum(r["rule"] == "bem" for r in rows.values()),
            }
        for m in io.METHODS[:-1]:
            comparisons.append({"dataset": d, "versus": m, **compare(cells["mem_bitemporal"], cells[m])})
    expected = {(d, m) for d in io.COUNTS for m in io.METHODS[:-1]}
    adjusted = holm({(x["dataset"], x["versus"]): x["sign_flip_p"] for x in comparisons})
    if set(adjusted) != expected:
        raise ValueError("Incomplete comparison family")
    old = {}
    if args.comparisons:
        with args.comparisons.open() as stream:
            aliases = io.indexed(csv.DictReader(stream), lambda r: (r["dataset"], r["versus"]))
        if aliases.keys() != expected:
            raise ValueError("Unexpected comparison export")
        old = holm({k: float(row["sign_flip_p"]) for k, row in aliases.items()})
    for row in comparisons:
        k = row["dataset"], row["versus"]
        row["holm_p"] = adjusted[k]
        if old:
            row["archived_wandb_holm_p"] = old[k]
    result = {
        "metrics": {"/".join(k): v for k, v in results.items()},
        "comparisons": comparisons,
        "audit": {"/".join(k): v for k, v in audits.items()},
        "evidence_correctness": None,
        "bootstrap_draws": 10000,
        "sign_flip_draws_max": 100000,
        "seed": io.SEED,
    }
    io.save(args.output / "p0" / "summary.json", result)
    return result

from collections import defaultdict
from statistics import mean


def rate(values):
    values = list(values)
    hits = sum(values)
    return {"hits": hits, "n": len(values), "rate": hits / len(values) if values else None}


def groups(rows, field):
    result = defaultdict(list)
    for row in rows:
        if row[field] is not None:
            result[row["episode"], row[field]].append(row)
    return result.values()


def summarize(rows):
    def accuracy(subset):
        return rate(r["evidence_correct"] for r in subset)

    switches = list(groups(rows, "switch"))
    pairs = list(groups(rows, "pair"))
    valid_pairs = list(groups(rows, "valid_pair"))
    if any(len(g) != 3 for g in switches) or any(len(g) != 2 for g in pairs + valid_pairs):
        raise ValueError("evaluation contains a partial switching or bitemporal group")
    def joint(group):
        return all(row["evidence_correct"] for row in group)

    return {
        "evidence_accuracy": accuracy(rows),
        "answer_accuracy": rate(r["answer_correct"] for r in rows),
        "current_accuracy": accuracy(r for r in rows if r["kind"] == "current"),
        "historical_recall": accuracy(r for r in rows if r["kind"] == "historical"),
        "revision_accuracy": accuracy(r for r in rows if r["kind"] == "revision"),
        "abstention_accuracy": accuracy(r for r in rows if r["kind"] == "unknown"),
        "suppression_leakage": rate(r["leaked"] for r in rows if r["has_competitor"]),
        "reactivation_accuracy": rate(joint(g[:2]) for g in switches if g[1]["reactivation"]),
        "stateful_switching_accuracy": rate(joint(g) for g in switches),
        "bitemporal_paired_accuracy": rate(joint(g) for g in pairs),
        "temporal_conflict_paired_accuracy": rate(joint(g) for g in valid_pairs),
        "bitemporal_changed": rate(joint(g) for g in pairs if g[0]["gold"] != g[1]["gold"]),
        "bitemporal_unchanged": rate(joint(g) for g in pairs if g[0]["gold"] == g[1]["gold"]),
        "mean_stored_records": mean(r["bank_size"] for r in rows),
    }

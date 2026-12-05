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

    by_factor = {f"factor:{name}": accuracy(r for r in rows if r["factor"] == name)
                 for name in sorted({r["factor"] for r in rows})}
    return {
        "evidence_accuracy": accuracy(rows),
        "answer_accuracy": rate(r["answer_correct"] for r in rows),
        "current_accuracy": accuracy(r for r in rows if r["kind"] == "current"),
        "historical_recall": accuracy(r for r in rows if r["kind"] == "historical"),
        "revision_accuracy": accuracy(r for r in rows if r["kind"] == "revision"),
        "abstention_accuracy": accuracy(r for r in rows if r["kind"] == "unknown"),
        "suppression_leakage": rate(r["leaked"] for r in rows if r["has_competitor"]),
        "reactivation_accuracy": rate(joint(g[:2]) for g in switches if g[1]["reactivation"]),
        # Current answers right but the past lost: what destructive updates do.
        "over_suppression": rate(g[0]["evidence_correct"] and g[2]["evidence_correct"] and not g[1]["evidence_correct"]
                                 for g in switches if g[1]["reactivation"]),
        "stateful_switching_accuracy": rate(joint(g) for g in switches),
        "bitemporal_paired_accuracy": rate(joint(g) for g in pairs),
        "temporal_conflict_paired_accuracy": rate(joint(g) for g in valid_pairs),
        "bitemporal_changed": rate(joint(g) for g in pairs if g[0]["gold"] != g[1]["gold"]),
        "bitemporal_unchanged": rate(joint(g) for g in pairs if g[0]["gold"] == g[1]["gold"]),
        "mean_stored_records": mean(r["bank_size"] for r in rows),
        **by_factor,
    }


class EpisodeMetrics:
    """Accumulate complete groups and weight each rate by its own denominator."""

    def __init__(self):
        self.hits = defaultdict(int)
        self.counts = defaultdict(int)
        self.stored_records = 0
        self.queries = 0
        self.input_tokens = 0

    def update(self, rows):
        for name, score in summarize(rows).items():
            if name != "mean_stored_records":
                self.hits[name] += score["hits"]
                self.counts[name] += score["n"]
        self.queries += len(rows)
        self.input_tokens += sum(row.get("input_tokens", 0) for row in rows)
        self.stored_records += sum(row["bank_size"] for row in rows)

    def scores(self):
        result = {name: {"hits": self.hits[name], "n": n,
                         "rate": self.hits[name] / n if n else None}
                  for name, n in self.counts.items()}
        result["mean_stored_records"] = self.stored_records / self.queries
        if self.input_tokens:
            result["total_input_tokens"] = self.input_tokens
            result["mean_input_tokens"] = self.input_tokens / self.queries
        return result

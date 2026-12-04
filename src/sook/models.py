"""A small supervised temporal gate for CPU bring-up on structured observations."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

from sook.retrieval import in_scope, matches, relevance

FEATURES = ("bias", "key_match", "scope_match", "specific_scope", "future", "expired",
            "withdrawn", "newer_effective_count", "specific_competitor", "relevance")


def candidate_features(records, query):
    revoked = {r.supersedes for r in records if r.supersedes is not None}
    eligible = [r for r in records if matches(r, query) and in_scope(r, query)
                and r.applies(query.valid_at) and r.memory_id not in revoked]
    for r in records:
        newer = sum(other.valid_from > r.valid_from and other.condition == r.condition
                    for other in eligible)
        specific = r.condition is None and any(other.condition is not None for other in eligible)
        yield r, (
            1., matches(r, query), in_scope(r, query),
            r.condition is not None and r.condition == query.condition,
            r.valid_from > query.valid_at,
            r.valid_until is not None and r.valid_until <= query.valid_at,
            r.memory_id in revoked, min(4, newer), specific, relevance(r, query),
        )


def sigmoid(value):
    return 1 / (1 + math.exp(-max(-50., min(50., value))))


@dataclass
class TemporalGate:
    weights: list[float]

    def probability(self, features):
        return sigmoid(sum(w * x for w, x in zip(self.weights, features, strict=True)))

    def select(self, records, query):
        scored = []
        for record, features in candidate_features(records, query):
            p = self.probability(features)
            if p >= 0.5:
                scored.append((features[-1] + math.log(p), record))
        if not scored:
            return None
        # Equal scores mean the features cannot separate the candidates. Prefer the later
        # assertion, as the resolver does, never the opaque ID, and abstain on a remaining conflict.
        best = max(score for score, _ in scored)
        tied = [record for score, record in scored if score == best]
        latest = max(record.recorded_at for record in tied)
        tied = [record for record in tied if record.recorded_at == latest]
        if len({record.value for record in tied}) > 1:
            return None
        return min(record.memory_id for record in tied)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"features": FEATURES, "weights": self.weights}, indent=2) + "\n",
                        encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["features"] != list(FEATURES) or len(data["weights"]) != len(FEATURES):
            raise ValueError("checkpoint feature schema mismatch")
        return cls(data["weights"])

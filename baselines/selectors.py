"""Non-oracle baselines see the same observed records and public query as SOOK."""
from sook.retrieval import in_scope, matches, relevance


def resolve(records, query, *, corrections, specificity=True, effective=True):
    """`specificity` and `effective` exist only to ablate the rule (evaluation/factors.py)."""
    revoked = {r.supersedes for r in records if r.supersedes} if corrections else set()
    active = [r for r in records if matches(r, query) and in_scope(r, query)
              and r.memory_id not in revoked and r.applies(query.valid_at)]
    if not active:
        return None

    def priority(record):
        order = (record.valid_from, record.recorded_at) if effective else (record.recorded_at,)
        return (specificity and record.condition is not None, *order)

    best = max(map(priority, active))
    tied = [r for r in active if priority(r) == best]
    if len({r.value for r in tied}) > 1:
        return None
    return min(r.memory_id for r in tied)


def replay(records, query):
    if not records:
        return None
    return max(records, key=lambda r: relevance(r, query)).memory_id


def latest(records, query):
    relevant = [r for r in records if matches(r, query) and in_scope(r, query)]
    if not relevant:
        return None
    return max(relevant, key=lambda r: (r.recorded_at, r.memory_id)).memory_id


def versioned_rag(records, query):
    return resolve(records, query, corrections=False)


def temporal_resolver(records, query):
    return resolve(records, query, corrections=True)


# Hard forgetting reads its deleting store (runner) with the resolver's rule, so deletion is the only difference.
BASELINES = {"replay": replay, "append_only": latest, "hard_forgetting": temporal_resolver,
             "versioned_rag": versioned_rag, "temporal_resolver": temporal_resolver}

"""Non-oracle baselines see the same observed records and public query as SOOK."""
from benchmarks.schema import EVENT
from sook.retrieval import in_scope, matches, relevance


def resolve(records, query, *, corrections, specificity=True, effective=True, status=True, anchors=True):
    """Drafts stay stored but are not in force; a start dated by an event counts once a record of
    that event is known. `specificity`, `effective`, `status` and `anchors` exist only to ablate
    the rule (evaluation/factors.py)."""
    in_force = [r for r in records if not (status and r.status == "draft")]
    events = {r.subject for r in records if r.relation == EVENT}
    revoked = {r.supersedes for r in in_force if r.supersedes} if corrections else set()
    active = [r for r in in_force if matches(r, query) and in_scope(r, query) and r.memory_id not in revoked
              and (not anchors or r.anchor is None or r.anchor in events)
              and r.valid_from is not None and r.applies(query.valid_at)]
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

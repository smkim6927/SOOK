"""Run selectors on the same public observations. Only the oracle receives gold."""
from baselines.selectors import BASELINES
from sook.memory import LatestOnlyBank, MemoryBank


def run_episode(episode, method, gate=None):
    bank = LatestOnlyBank() if method == "hard_forgetting" else MemoryBank()
    pending = iter(sorted(episode.records, key=lambda r: r.recorded_at))
    upcoming = next(pending, None)
    for probe in episode.probes:
        query = probe.query
        while upcoming is not None and upcoming.recorded_at <= query.known_at:
            bank.observe(upcoming)
            upcoming = next(pending, None)
        records = bank.snapshot(query.known_at)
        if method == "oracle":
            selected = probe.gold_id
        elif method == "sook_gate":
            if gate is None:
                raise ValueError("sook_gate needs a fitted checkpoint")
            selected = gate.select(records, query)
        else:
            selected = BASELINES[method](records, query)
        # The trace may contain evaluation labels; it is never input to another turn.
        visible = {r.memory_id: r for r in records}
        if selected is not None and selected not in visible:
            raise ValueError(f"{method} returned an unavailable record: {selected}")
        truth = next((r.value for r in episode.records if r.memory_id == probe.gold_id), None)
        answer = visible[selected].value if selected is not None else None
        yield {
            "source": episode.source, "split": episode.split, "family": episode.family_id,
            "episode": episode.episode_id, "method": method, "query": query.query_id,
            "valid_at": query.valid_at.isoformat(), "known_at": query.known_at.isoformat(),
            "kind": probe.kind, "gold": probe.gold_id, "selected": selected,
            "evidence_correct": selected == probe.gold_id, "answer_correct": answer == truth,
            "gold_value": truth, "answer": answer,
            "has_competitor": bool(probe.suppressed_ids), "leaked": selected in probe.suppressed_ids,
            "switch": probe.switch_group, "pair": probe.bitemporal_pair, "valid_pair": probe.valid_time_pair,
            "reactivation": probe.reactivation, "bank_size": len(records),
        }

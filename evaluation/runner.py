"""Run selectors on the same public observations. Only the oracle receives gold."""
import json

from baselines.nl import NL_BASELINES, blind
from baselines.selectors import BASELINES
from evaluation.factors import deciding_factor
from evaluation.metrics import EpisodeMetrics
from sook.memory import LatestOnlyBank, MemoryBank
from sook.tracking import advance, log_scores, progress, reporting_interval


# Methods that read the structured fields. Notice data hides them from selectors; only the
# Temporal Resolver may read them there, as the structure oracle.
FIELD_READERS = (set(BASELINES) - {"temporal_resolver"}) | {"sook_gate"}


def run_episode(episode, method, gate=None):
    if episode.source.endswith("-nl") and method in FIELD_READERS:
        raise ValueError(f"{method} reads structured fields, which notice data hides; "
                         f"use a notice reader ({', '.join(NL_BASELINES)}) or a text-mode selector")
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
        elif method in ("sook_gate", "qwen_base", "paired_sft"):
            if gate is None:
                raise ValueError(f"{method} needs a selector")
            selected = gate.select(records, query)
        elif method == "llm_reader":
            if gate is None:
                raise ValueError("llm_reader needs a reader")
            selected = gate.select([blind(r) for r in records], query)
        elif method in NL_BASELINES:
            selected = NL_BASELINES[method]([blind(r) for r in records], query)
        else:
            selected = BASELINES[method](records, query)
        # The trace may contain evaluation labels; it is never input to another turn.
        visible = {r.memory_id: r for r in records}
        if selected is not None and selected not in visible:
            raise ValueError(f"{method} returned an unavailable record: {selected}")
        truth = next((r.value for r in episode.records if r.memory_id == probe.gold_id), None)
        answer = visible[selected].value if selected is not None else None
        row = {
            "source": episode.source, "split": episode.split, "family": episode.family_id,
            "episode": episode.episode_id, "method": method, "query": query.query_id,
            "valid_at": query.valid_at.isoformat(), "known_at": query.known_at.isoformat(),
            "kind": probe.kind, "gold": probe.gold_id, "selected": selected,
            "evidence_correct": selected == probe.gold_id, "answer_correct": answer == truth,
            "gold_value": truth, "answer": answer,
            "has_competitor": bool(probe.suppressed_ids), "leaked": selected in probe.suppressed_ids,
            "switch": probe.switch_group, "pair": probe.bitemporal_pair, "valid_pair": probe.valid_time_pair,
            "contrast": probe.contrast,
            "reactivation": probe.reactivation, "bank_size": len(records),
            "factor": deciding_factor([r for r in episode.records if r.recorded_at <= query.known_at],
                                      query, probe.gold_id),
        }
        if method in ("qwen_base", "paired_sft"):
            row["input_tokens"] = gate.input_tokens
        yield row


def evaluate_methods(episodes, methods, selectors, output, run=None, *, default_log_interval=10):
    """Write predictions and publish cumulative metrics after complete episodes."""
    output.mkdir(parents=True, exist_ok=True)
    source, split = episodes[0].source, episodes[0].split
    report = {"source": source, "split": split, "episodes": len(episodes),
              "families": len({e.family_id for e in episodes}), "methods": {}}
    interval = reporting_interval(default_log_interval)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as out, \
            progress(len(episodes) * len(methods), f"{source} {split}", "method-ep") as bar:
        for method in methods:
            totals = EpisodeMetrics()
            if run is not None:
                run.define_metric(f"{method}/*", step_metric=f"{method}/episodes")
            for i, episode in enumerate(episodes, 1):
                rows = list(run_episode(episode, method, selectors.get(method)))
                totals.update(rows)
                for row in rows:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                advance(bar, method=method)
                if run is not None and (i == 1 or i % interval == 0 or i == len(episodes)):
                    log_scores(run, method, totals.scores(), episodes=i, queries=totals.queries)
            summary = totals.scores()
            report["methods"][method] = summary
            acc = summary["evidence_accuracy"]
            print(f"{method:18} {acc['hits']:>5}/{acc['n']}  evidence ID or correct abstention")
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report

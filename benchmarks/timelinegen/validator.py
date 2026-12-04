from collections import defaultdict


def validate_episode(episode):
    if not episode.records or not episode.probes:
        raise ValueError(f"empty episode {episode.episode_id}")
    records = {r.memory_id: r for r in episode.records}
    if len(records) != len(episode.records):
        raise ValueError("duplicate memory ID")
    for record in records.values():
        if record.valid_until is not None and record.valid_until <= record.valid_from:
            raise ValueError(f"empty or inverted interval for {record.memory_id}")
        if record.supersedes is not None:
            prev = records.get(record.supersedes)
            if prev is None or prev.recorded_at >= record.recorded_at:
                raise ValueError(f"supersedes must identify an earlier record: {record.memory_id}")
            if (prev.subject, prev.relation, prev.condition) != (record.subject, record.relation, record.condition):
                raise ValueError("supersession crosses keys or scopes")
    last = None
    questions = set()
    for probe in episode.probes:
        q = probe.query
        if last is not None and q.known_at < last:
            raise ValueError("observation time moves backwards in an interactive episode")
        last = q.known_at
        if q.query_id in questions:
            raise ValueError(f"duplicate query ID {q.query_id}")
        questions.add(q.query_id)
        visible = {r.memory_id for r in records.values() if r.recorded_at <= q.known_at}
        if probe.gold_id is not None:
            if probe.gold_id not in visible or not records[probe.gold_id].applies(q.valid_at):
                raise ValueError(f"invisible or out-of-interval gold for {q.query_id}")
            target = records[probe.gold_id]
            if (target.subject, target.relation) != (q.subject, q.relation) or target.condition not in (None, q.condition):
                raise ValueError(f"gold is outside the query key or condition for {q.query_id}")
        if probe.gold_id in probe.suppressed_ids or not set(probe.suppressed_ids) <= visible:
            raise ValueError(f"invalid suppression label for {q.query_id}")
    for field, expected in (("switch_group", 3), ("bitemporal_pair", 2), ("valid_time_pair", 2)):
        groups = defaultdict(list)
        for probe in episode.probes:
            key = getattr(probe, field)
            if key is not None:
                groups[key].append(probe)
        for probes in groups.values():
            if len(probes) != expected:
                raise ValueError(f"invalid group length in {field}")
            if len({(p.query.subject, p.query.relation, p.query.condition) for p in probes}) != 1:
                raise ValueError(f"query key changes within {field}")
            valid_times = [p.query.valid_at for p in probes]
            cutoffs = [p.query.known_at for p in probes]
            gold_ids = [p.gold_id for p in probes]
            if field == "bitemporal_pair" and (valid_times[0] != valid_times[1] or cutoffs[0] >= cutoffs[1]):
                raise ValueError("a bitemporal pair changes the information cutoff at fixed valid time")
            if field != "bitemporal_pair" and (len(set(cutoffs)) != 1 or valid_times[0] == valid_times[1]):
                raise ValueError(f"{field} needs distinct valid times at a fixed information cutoff")
            if field == "switch_group" and (gold_ids[0] != gold_ids[2] or gold_ids[0] == gold_ids[1]
                                            or valid_times[0] != valid_times[2]):
                raise ValueError("switching triplet must return to its first target")


def validate_split(episodes):
    families = {}
    ids = set()
    for episode in episodes:
        validate_episode(episode)
        if episode.episode_id in ids:
            raise ValueError(f"duplicate episode {episode.episode_id}")
        ids.add(episode.episode_id)
        if families.setdefault(episode.family_id, episode.split) != episode.split:
            raise ValueError(f"family split leakage: {episode.family_id}")

"""Build a structured E1 selection probe from the two released 1k versions."""
from collections import Counter
from datetime import date, timedelta
import json
import re

from benchmarks.schema import Episode, MemoryRecord, Probe, Query, write_episodes
from benchmarks.timelinegen.validator import validate_episode

ONE_DAY = timedelta(days=1)
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")
NAMED_DATE = re.compile(r"In (?:([A-Z][a-z]+) )?(\d{4}),")


class UnscorableRange(ValueError):
    """An upstream interval cannot identify two unambiguous probes."""


def named_span(question):
    """[start, end) of the month or year an "In [Month] YYYY," question names, else None."""
    m = NAMED_DATE.match(question)
    if m is None or (m[1] is not None and m[1] not in MONTHS):
        return None
    year = int(m[2])
    if m[1] is None:
        return date(year, 1, 1), date(year + 1, 1, 1)
    month = MONTHS.index(m[1]) + 1
    return date(year, month, 1), date(year + month // 12, month % 12 + 1, 1)


def interval(text):
    first, sep, last = text.partition(" to ")
    start = date.fromisoformat(first)
    if last == "...":
        return start, None
    end = date.fromisoformat(last) if sep else start
    if end < start:
        raise UnscorableRange("inverted_interval")
    return start, end + ONE_DAY  # calendar-day endpoints in this adapter are inclusive in the input


def anchors(old, new):
    a, b = old
    c, d = new
    if a >= c or b is None:
        raise UnscorableRange("no_exclusive_historical_anchor")
    old_end = min(b, c)
    old_at = a + (old_end - ONE_DAY - a) // 2
    # Avoid shared endpoints. An updated point event might lie wholly in the old interval.
    new_start = max(b, c)
    if d is not None and new_start >= d:
        raise UnscorableRange("no_exclusive_updated_anchor")
    new_at = new_start if d is None else new_start + (d - ONE_DAY - new_start) // 2
    return old_at, new_at


def adapt(row, version):
    raw = row["_raw"]
    intervals = [interval(raw[f"{side}_time_range"]) for side in ("before", "after")]
    times = anchors(*intervals)
    eid = f"timeconflict/{version}/{row['case_id']}"
    # These are external snapshots without publication dates. Both records become available together.
    snapshot = max(times)
    subject = row["requested_rewrite"]["subject"]
    relation = raw["relation_label"]
    records, probes = [], []
    for i, (side, span, valid_at) in enumerate(zip(("before", "after"), intervals, times, strict=True)):
        key = f"m{i}"
        qa = row["qa_evaluation"][side]
        value = row["answer" if i == 0 else "new_answer"]
        prompts = qa["question"]
        if qa["answer"] != value or not isinstance(prompts, list) or not prompts or not prompts[0].strip():
            raise ValueError(f"{eid}: question/gold does not match the released fact")
        records.append(MemoryRecord(key, subject, relation, value, f"{subject} — {relation}: {value}",
                                    span[0], span[1], snapshot, None, f"{eid}/{side}"))
        # Use the first released wording per side, together with an explicit in-range anchor.
        query = Query(f"{eid}/{side}", prompts[0], subject, relation, valid_at, snapshot)
        kind = "historical" if side == "before" else "current"
        probes.append(Probe(query, kind, key, (f"m{1-i}",), valid_time_pair="before-after"))
    return Episode(eid, f"timeconflict/{row['case_id']}", "external", f"timeconflict_{version}",
                   tuple(records), tuple(probes))


def prepare(path, dest):
    version = "fictional" if "Fictional" in path.name else "factual"
    inventory = Counter()
    rejects = []
    def episodes():
        with path.open(encoding="utf-8") as src:
            for line in src:
                row = json.loads(line)
                inventory["source_rows"] += 1
                try:
                    episode = adapt(row, version)
                except UnscorableRange as exc:
                    rejects.append({"case_id": row["case_id"], "reason": str(exc)})
                    continue
                validate_episode(episode)
                inventory["episodes"] += 1
                inventory["questions"] += len(episode.probes)
                # The anchor is picked inside the gold interval; count where it leaves the asked date.
                before, gold = episode.probes[0].query, episode.records[0]
                span = named_span(before.text)
                if span is not None:
                    start, end = span
                    inventory["before_names_a_date"] += 1
                    inventory["before_anchor_outside_named_date"] += not start <= before.valid_at < end
                    inventory["before_gold_misses_named_date"] += not (
                        gold.valid_from < end and (gold.valid_until is None or start < gold.valid_until))
                yield episode
    write_episodes(dest / f"{version}.jsonl", episodes())
    (dest / f"{version}.excluded.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rejects), encoding="utf-8")
    return {**inventory, "excluded": dict(Counter(row["reason"] for row in rejects))}

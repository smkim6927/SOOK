"""Selectors for natural-language notices (`benchmarks/timelinegen/narrate.py`).

They receive records with every structured field blanked: only the ID, the posting day and the
notice text remain. Fields are rebuilt by reading the text, then the Temporal Resolver runs on
them. A notice the reader cannot read falls back to "valid from its posting day, no end, no
condition, corrects nothing", the usual default when no date is found.
"""
from dataclasses import replace
from datetime import timedelta
import re

from baselines.selectors import resolve
from benchmarks.timelinegen.narrate import MONTHS, WEEKDAYS, parse

HIDDEN = dict(subject=None, relation=None, value=None, valid_from=None, valid_until=None,
              supersedes=None, condition=None)
NOT_VALUES = {"Service", "Notice", "Correction", "Update", "Heads", "Please", *MONTHS, *WEEKDAYS}


def blind(record):
    return replace(record, **HIDDEN)


def read_loosely(text, posted, query):
    """Subject and value from surface cues; the record is assumed valid from its posting day."""
    body = text.split(": ", 1)[1] if text.startswith(("Correction", "Update")) else text
    subject = re.search(r"Service \d+(?: annex)?", body)
    values = [w for w in re.findall(r"\b[A-Z][a-z]+\b", body) if w not in NOT_VALUES]
    return {"subject": subject[0] if subject else None,
            "relation": query.relation if query.relation in body else None,
            "value": values[0] if values else None, "valid_from": posted, "last_day": None,
            "condition": None, "ref_day": None, "ref_value": None}


def rebuild(records, query, books):
    """Structured records from notice text; links are found by the referenced day and value."""
    read = {}
    for r in records:
        fields = parse(r.text, r.recorded_at, books) if books else None
        read[r.memory_id] = fields or read_loosely(r.text, r.recorded_at, query)
    out = []
    for r in records:
        f = read[r.memory_id]
        target = next((o.memory_id for o in records if f["ref_day"] is not None
                       and o.recorded_at == f["ref_day"] and read[o.memory_id]["value"] == f["ref_value"]
                       and read[o.memory_id]["subject"] == f["subject"]), None)
        out.append(replace(r, subject=f["subject"], relation=f["relation"], value=f["value"],
                           valid_from=f["valid_from"], supersedes=target, condition=f["condition"],
                           valid_until=f["last_day"] + timedelta(1) if f["last_day"] else None))
    return out


def rule_seen(records, query):
    """A reader written for the training wording only (the rule baseline)."""
    return resolve(rebuild(records, query, ("seen",)), query, corrections=True)


def rule_full(records, query):
    """A reader that covers every wording: shows the text alone determines the gold."""
    return resolve(rebuild(records, query, ("seen", "unseen")), query, corrections=True)


def notice_recency(records, query):
    """Latest posted notice about the queried subject and relation, ignoring every date in it."""
    rebuilt = rebuild(records, query, ())
    hits = [r for r in rebuilt if r.subject == query.subject and r.relation == query.relation]
    return max(hits, key=lambda r: (r.recorded_at, r.memory_id)).memory_id if hits else None


NL_BASELINES = {"nl_rule_seen": rule_seen, "nl_rule_full": rule_full, "nl_recency": notice_recency}

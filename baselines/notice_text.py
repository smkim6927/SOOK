"""Baselines operating on the same public notice text as the language model."""
from datetime import date, timedelta
import re

from benchmarks.timelinegen.notices import NUMBERS

ISO = r"\d{4}-\d{2}-\d{2}"


def latest_mention(snapshot):
    candidates = [n for n in snapshot.notices if n.text.startswith(("Signed order.", "Draft order."))]
    return max(candidates, key=lambda n: n.posted).id if candidates else None


def effective_date(notice, events, compose):
    literal = re.search(rf"(?:from|effective on) ({ISO})\.", notice.text)
    if literal:
        return date.fromisoformat(literal[1])
    if compose:
        relative = re.search(r"starting (\w+) days (?:before this notice|prior to publication)\.", notice.text)
        if relative and relative[1] in NUMBERS:
            return notice.posted - timedelta(days=NUMBERS.index(relative[1]))
        linked = re.search(r"the day (before|after) the (.+)\.", notice.text)
        if linked and linked[2] in events:
            offset = 1 if linked[1] == "after" else -1
            return events[linked[2]] + timedelta(days=offset)
    return None


def resolve_text(snapshot, *, compose):
    events = {}
    for n in snapshot.notices:
        match = re.fullmatch(rf"Calendar\. The (.+) took place on ({ISO})\.", n.text)
        if match:
            events[match[1]] = date.fromisoformat(match[2])
    eligible = []
    for n in snapshot.notices:
        if n.text.startswith("Signed order."):
            start = effective_date(n, events, compose)
            if start is not None and start <= snapshot.target:
                eligible.append((start, n.posted, n.id))
    return max(eligible)[2] if eligible else None

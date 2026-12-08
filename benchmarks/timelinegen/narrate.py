"""Write TimelineGen records as natural-language notices.

Structured stories give every selector the effective day, end day, condition and correction link
as fields, so the Temporal Resolver is exact by construction. Here each record keeps only its
memory ID, posting day (the message timestamp) and a notice text; the gold and the fields stay in
the file for scoring and for the structure-oracle resolver.

The notice states every field, but in words: the effective day relative to the posting day
("5 days from today", "this Friday"), the end as a last day, and the corrected notice by its
posting day and value ("Correction to the notice of yesterday about Elm"). Two phrasebooks
share no template or date form: `seen` is used for training splits, `unseen` tests whether a
reader generalises to new wording.

`discourse=True` words corrections against the notice they correct instead of the posting day.
A correction that keeps the value only moves the start ("it now takes effect 5 days later"), so
its day is the corrected notice's effective day plus the shift; a correction with a new value
names only the value it replaces ("..., replacing the change to Elm"), meaning the latest
earlier notice on the same subject and relation with that value. A date tagger anchored to the
posting day, as off-the-shelf taggers are, misreads the first; a reader that links only by an
explicit "Correction to ..." header misses the second.

Ported from the matched public-notice snapshots: a draft carries a status phrase ("Draft, not
yet in force: "); an event-dated start reads "the day after the dock inspection", and a later
calendar note ("Calendar: the dock inspection was 3 days before today.") dates the event; the
unseen book also counts days back in words ("three days prior to publication").

`parse` reads every wording, and `compose` resolves the cross-notice references; together they
recover every field exactly.
"""
import argparse
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from random import Random
import re

from benchmarks.schema import EVENT, read_episodes, write_episodes

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
NUMBERS = {2: "two", 3: "three", 4: "four"}
DAY_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


# --- date expressions --------------------------------------------------------------------------

def day_forms(day, posted, book):
    """Every expression in `book` that names `day` unambiguously, given the posting day."""
    delta = (day - posted).days
    forms = []
    if book == "seen":
        forms.append(f"{day.day} {MONTHS[day.month - 1]} {day.year}")
        forms.append({0: "today", 1: "tomorrow", -1: "yesterday"}.get(
            delta, f"{abs(delta)} days {'from' if delta > 0 else 'before'} today"))
    else:
        forms.append(day.isoformat())
        if abs(delta) < 150:
            forms.append(f"{MONTHS[day.month - 1]} {day.day}")
        if 2 <= abs(delta) <= 6:
            forms.append(f"{'this' if delta > 0 else 'last'} {WEEKDAYS[day.weekday()]}")
        if delta and delta % 7 == 0 and abs(delta) // 7 in NUMBERS:
            n = NUMBERS[abs(delta) // 7]
            forms.append(f"{n} weeks from now" if delta > 0 else f"{n} weeks back")
        if delta in (2, -2):
            forms.append("the day after tomorrow" if delta > 0 else "the day before yesterday")
        if -delta in DAY_WORDS:
            forms.append(f"{DAY_WORDS[-delta]} days prior to publication")
    return forms


def read_day(text, posted, books):
    """Inverse of `day_forms` for the given phrasebooks; None if the text is not a known form."""
    m = re.fullmatch(r"(\d{1,2}) ([A-Z][a-z]+) (\d{4})", text)
    if "seen" in books and m and m[2] in MONTHS:
        return date(int(m[3]), MONTHS.index(m[2]) + 1, int(m[1]))
    seen_rel = {"today": 0, "tomorrow": 1, "yesterday": -1}
    if "seen" in books:
        if text in seen_rel:
            return posted + timedelta(seen_rel[text])
        if m := re.fullmatch(r"(\d+) days (from|before) today", text):
            return posted + timedelta(int(m[1]) * (1 if m[2] == "from" else -1))
    if "unseen" not in books:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return date.fromisoformat(text)
    if (m := re.fullmatch(r"([A-Z][a-z]+) (\d{1,2})", text)) and m[1] in MONTHS:
        candidates = []
        for k in (-1, 0, 1):
            try:
                candidates.append(date(posted.year + k, MONTHS.index(m[1]) + 1, int(m[2])))
            except ValueError:  # 29 February in a non-leap year
                pass
        return min(candidates, key=lambda d: abs((d - posted).days), default=None)
    if (m := re.fullmatch(r"(this|last) ([A-Z][a-z]+)", text)) and m[2] in WEEKDAYS:
        step = 1 if m[1] == "this" else -1
        return next(posted + timedelta(step * k) for k in range(2, 7)
                    if (posted + timedelta(step * k)).weekday() == WEEKDAYS.index(m[2]))
    if (m := re.fullmatch(r"(\w+) days prior to publication", text)) and m[1] in DAY_WORDS.values():
        return posted - timedelta(next(k for k, v in DAY_WORDS.items() if v == m[1]))
    words = {v: k for k, v in NUMBERS.items()}
    if (m := re.fullmatch(r"(\w+) weeks (from now|back)", text)) and m[1] in words:
        return posted + timedelta(7 * words[m[1]] * (1 if m[2] == "from now" else -1))
    return {"the day after tomorrow": posted + timedelta(2),
            "the day before yesterday": posted - timedelta(2)}.get(text)


# --- notices -----------------------------------------------------------------------------------

TEMPLATES = {
    "seen": ("{ref}{subject} {relation}: {value}, effective {start}{end}{cond}.",
             "{ref}Notice: effective {start}, the {relation} for {subject} is {value}{end}{cond}."),
    "unseen": ("{ref}Heads up, the {relation} for {subject} will be {value} as of {start}{end}{cond}.",
               "{ref}Please note: {subject} uses {value} as its {relation} starting {start}{end}{cond}."),
}
END = {"seen": " through {last}", "unseen": " until {last} inclusive"}
COND = {"seen": " on {c} shifts", "unseen": ", {c} shift only"}
REF = {"seen": "Correction to the notice of {day} about {value}: ",
       "unseen": "Update to the {day} notice about {value}: "}
SHIFT = {"seen": "{ref}it now takes effect {n} {way}.", "unseen": "{ref}the start is {way} by {n}."}
WAYS = {"seen": ("later", "earlier"), "unseen": ("pushed back", "brought forward")}
STATUS = {"seen": "Draft, not yet in force: ", "unseen": "Unsigned proposal: "}
ANCHOR = {"seen": "the day {way} the {event}", "unseen": "one day {way} the {event}"}
EVENT_NOTE = {"seen": "Calendar: the {event} was {day}.", "unseen": "Log entry: the {event} was held {day}."}
REPLACE = {"seen": "Revised: the {relation} for {subject} is {value}, effective {start}{end}{cond}, "
                   "replacing the change to {old}.",
           "unseen": "Change of plan: {subject} will use {value} as its {relation} as of {start}{end}{cond} "
                     "instead of {old}."}


def phrasing(record, target, discourse):
    if target is None:
        return "plain"
    if not discourse:
        return "ref"
    keep = ("subject", "relation", "value", "valid_until", "condition")
    if all(getattr(record, k) == getattr(target, k) for k in keep):
        return "shift"
    return "replace" if record.value != target.value else "ref"


def render(record, target, book, rng, discourse=False, events=None):
    """`target` is the record this one corrects (or None); `events` maps an event to its record."""
    pick = lambda day: rng.choice(day_forms(day, record.recorded_at, book))  # noqa: E731
    if record.relation == EVENT:
        return EVENT_NOTE[book].format(event=record.subject, day=pick(record.valid_from))
    status = STATUS[book] if record.status == "draft" else ""
    return status + _body(record, target, book, rng, pick, discourse, events)


def _body(record, target, book, rng, pick, discourse, events):
    kind = phrasing(record, target, discourse)
    ref = ""
    if kind in ("ref", "shift"):
        # "Update to the the day before yesterday notice" does not read.
        days = [d for d in day_forms(target.recorded_at, record.recorded_at, book) if not d.startswith("the ")]
        ref = REF[book].format(day=rng.choice(days), value=target.value)
    if kind == "shift":
        n = (record.valid_from - target.valid_from).days
        return SHIFT[book].format(ref=ref, n=f"{abs(n)} day{'s' * (abs(n) != 1)}", way=WAYS[book][n < 0])
    end = (END[book].format(last=pick(record.valid_until - timedelta(1)))
           if record.valid_until is not None else "")
    cond = COND[book].format(c=record.condition) if record.condition else ""
    if record.anchor:
        offset = (record.valid_from - events[record.anchor].valid_from).days
        start = ANCHOR[book].format(way="after" if offset > 0 else "before", event=record.anchor)
    else:
        start = pick(record.valid_from)
    fields = dict(subject=record.subject, relation=record.relation, value=record.value,
                  start=start, end=end, cond=cond)
    if kind == "replace":
        return REPLACE[book].format(old=target.value, **fields)
    return rng.choice(TEMPLATES[book]).format(ref=ref, **fields)


KEY, REL, VAL = r"(?P<subject>Service \d+(?: annex)?)", r"(?P<relation>[a-z ]+)", r"(?P<value>[A-Z]\w+)"
HEAD = r"(?:(?:Correction to the notice of|Update to the) (?P<ref>.+?)(?: notice)? about (?P<refv>[A-Z]\w+): )"
TAIL = r"(?: (?:through|until) (?P<last>.+?)(?: inclusive)?)?(?:(?: on|,) (?P<cond>\w+) shifts?(?: only)?)?"
SHAPES = [(book, re.compile(f"(?P<draft>{re.escape(STATUS[book])})?" + pattern)) for book, pattern in (
    ("seen", f"{HEAD}?{KEY} {REL}: {VAL}, effective (?P<start>.+?){TAIL}\\."),
    ("seen", f"{HEAD}?Notice: effective (?P<start>.+?), the {REL} for {KEY} is {VAL}{TAIL}\\."),
    ("unseen", f"{HEAD}?Heads up, the {REL} for {KEY} will be {VAL} as of (?P<start>.+?){TAIL}\\."),
    ("unseen", f"{HEAD}?Please note: {KEY} uses {VAL} as its {REL} starting (?P<start>.+?){TAIL}\\."),
    ("seen", f"{HEAD}it now takes effect (?P<n>\\d+) days? (?P<way>later|earlier)\\."),
    ("unseen", f"{HEAD}the start is (?P<way>pushed back|brought forward) by (?P<n>\\d+) days?\\."),
    ("seen", f"Revised: the {REL} for {KEY} is {VAL}, effective (?P<start>.+?){TAIL}, "
             f"replacing the change to (?P<old>[A-Z]\\w+)\\."),
    ("unseen", f"Change of plan: {KEY} will use {VAL} as its {REL} as of (?P<start>.+?){TAIL} "
               f"instead of (?P<old>[A-Z]\\w+)\\."),
)] + [(book, re.compile(pattern)) for book, pattern in (
    ("seen", r"Calendar: the (?P<event>[a-z ]+) was (?P<start>.+)\."),
    ("unseen", r"Log entry: the (?P<event>[a-z ]+) was held (?P<start>.+)\."),
)]
ANCHORED = {"seen": re.compile(r"the day (after|before) the ([a-z ]+)"),
            "unseen": re.compile(r"one day (after|before) the ([a-z ]+)")}
LATER = {"later", "pushed back"}


def parse(text, posted, books=("seen", "unseen")):
    """Fields of one notice written in one of `books`, or None if its wording is not covered.

    A shift notice has no own fields yet: `shift` days apply to the notice it corrects (see
    `compose`). `ref_day` None with a `ref_value` means the latest earlier notice with that value.
    """
    m = next((m for book, shape in SHAPES if book in books and (m := shape.fullmatch(text))), None)
    if m is None:
        return None
    g = m.groupdict()
    day = lambda t: read_day(t, posted, books) if t else None  # noqa: E731
    fields = {"subject": g.get("subject"), "relation": g.get("relation"), "value": g.get("value"),
              "valid_from": day(g.get("start")), "last_day": day(g.get("last")), "condition": g.get("cond"),
              "ref_day": day(g.get("ref")), "ref_value": g.get("refv") or g.get("old"), "shift": None,
              "status": "draft" if g.get("draft") else None, "anchor": None, "offset": None}
    if g.get("n"):
        fields.update(value=g["refv"], shift=int(g["n"]) * (1 if g["way"] in LATER else -1))
    if g.get("event"):
        fields.update(subject=g["event"], relation=EVENT, value="held", last_day=fields["valid_from"])
    elif g.get("start") and fields["valid_from"] is None:
        anchored = next((a for b in books if (a := ANCHORED[b].fullmatch(g["start"]))), None)
        if anchored:
            fields.update(anchor=anchored[2], offset=1 if anchored[1] == "after" else -1)
    unread = [k for k, f in (("start", "valid_from"), ("last", "last_day"), ("ref", "ref_day"))
              if g.get(k) and fields[f] is None and not (k == "start" and fields["anchor"])]
    return None if unread else fields


def compose(records, read):
    """Resolve references between notices. `read` maps memory ID to `parse`-style fields.

    Returns (fields by memory ID with shifts applied, corrected memory ID or None by memory ID).
    A reference that matches no notice, or several equally late ones, links nothing.
    """
    fields = {r.memory_id: dict(read[r.memory_id]) for r in records}
    # An event-dated start is known once a record of the event is.
    events = {f["subject"]: f["valid_from"] for f in fields.values()
              if f["relation"] == EVENT and f["valid_from"] is not None}
    for f in fields.values():
        if f.get("anchor") and f["valid_from"] is None and f["anchor"] in events:
            f["valid_from"] = events[f["anchor"]] + timedelta(f["offset"])

    def target(r):
        f = fields[r.memory_id]
        if f["ref_value"] is None:
            return None
        hits = [o for o in records if o.memory_id != r.memory_id and o.recorded_at <= r.recorded_at
                and fields[o.memory_id]["value"] == f["ref_value"]
                and (f["ref_day"] is None or o.recorded_at == f["ref_day"])
                and (f["shift"] is not None or (fields[o.memory_id]["subject"], fields[o.memory_id]["relation"])
                     == (f["subject"], f["relation"]))]
        if not hits:
            return None
        latest = [o for o in hits if o.recorded_at == max(h.recorded_at for h in hits)]
        return latest[0].memory_id if len(latest) == 1 else None

    # A notice refers only to notices posted before it (or the same day), so read in posting order.
    links = {}
    for r in sorted(records, key=lambda r: (r.recorded_at, fields[r.memory_id]["shift"] is not None)):
        links[r.memory_id] = t = target(r)
        shift = fields[r.memory_id]["shift"]
        if shift is not None and t is not None and fields[t]["valid_from"] is not None:
            base = fields[t]
            fields[r.memory_id].update({k: base[k] for k in ("subject", "relation", "last_day", "condition")},
                                       valid_from=base["valid_from"] + timedelta(shift))
    return fields, links


def gold_fields(record):
    last = record.valid_until - timedelta(1) if record.valid_until is not None else None
    return (record.subject, record.relation, record.value, record.valid_from, last, record.condition,
            record.status, record.anchor)


def narrate(episode, book, seed, discourse=False):
    rng = Random(f"narrate/{book}/{seed}/{episode.episode_id}" + ("/discourse" if discourse else ""))
    by_id = {r.memory_id: r for r in episode.records}
    events = {r.subject: r for r in episode.records if r.relation == EVENT}
    records = tuple(replace(r, text=render(r, by_id.get(r.supersedes), book, rng, discourse, events))
                    for r in episode.records)
    read = {r.memory_id: parse(r.text, r.recorded_at, (book,)) for r in records}
    fields, links = compose(records, read) if None not in read.values() else ({}, {})
    for r in records:
        f = fields.get(r.memory_id)
        got = f and (f["subject"], f["relation"], f["value"], f["valid_from"], f["last_day"], f["condition"],
                     f["status"], f["anchor"])
        if got != gold_fields(r) or links.get(r.memory_id) != r.supersedes:
            raise ValueError(f"{episode.episode_id}: notice {r.memory_id} does not read back: {r.text}")
    return replace(episode, source="timelinegen-nl", records=records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="structured TimelineGen folder")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=911)
    args = parser.parse_args(argv)
    for path in sorted(args.data.glob("*.jsonl")):
        books = ("seen",) if path.stem in ("train", "dev") else ("seen", "unseen")
        for discourse in (False, True):
            for book in books:
                name = path.stem + "-discourse" * discourse + "-unseen" * (book == "unseen")
                write_episodes(args.output / f"{name}.jsonl",
                               (narrate(e, book, args.seed, discourse) for e in read_episodes(path)))
                print(f"{name}: {path}")


if __name__ == "__main__":
    main()

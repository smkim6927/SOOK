"""A notice reader that knows no TimelineGen template: a general date grammar plus cue words.

It plays the off-the-shelf pipeline (a TIMEX-style tagger such as HeidelTime or SUTime that
normalises every expression against the document date, then slot filling by cue words): dates
are anchored to the posting day, the start follows "effective / from / as of / starting", the
last day follows "through / until", a leading "draft / unsigned / not in force" clause marks a
draft, and a notice that opens with a correction cue and names a day and a value in its header
corrects the notice posted that day with that value. It does not date a start by an event
mentioned in another notice. Written from
general English date usage, not from `narrate`'s phrasebooks. `baselines.nl.generic` applies
the links and runs the Temporal Resolver.
"""
from datetime import date, timedelta
import re

MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december")
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
           "nine": 9, "ten": 10}
_M, _W, _N = "|".join(MONTHS), "|".join(WEEKDAYS), r"\d+|" + "|".join(NUMBERS)
DATE = re.compile(rf"""(?ix)
  (?P<iso>\d{{4}}-\d{{2}}-\d{{2}})
| (?P<d1>\d{{1,2}})\s(?P<m1>{_M})(?:,?\s(?P<y1>\d{{4}}))?
| (?P<m2>{_M})\s(?P<d2>\d{{1,2}})(?:,?\s(?P<y2>\d{{4}}))?
| (?:in\s)?(?P<n>{_N})\s(?P<unit>days?|weeks?)
  (?:\s(?P<dir>from\snow|from\stoday|hence|later|after\spublication|ago|back|before\stoday|earlier
  |before\sthis\snotice|prior\sto\spublication))?
| (?P<wdir>this|last|next|coming|past)\s(?P<wd>{_W})
| (?P<after2>(?:the\s)?day\safter\stomorrow) | (?P<before2>(?:the\s)?day\sbefore\syesterday)
| (?P<word>today|tomorrow|yesterday)
""")
START = re.compile(r"(?i)\b(effective|effect|from|as of|starting|beginning|begins|starts)\s*$")
END = re.compile(r"(?i)\b(through|until|till|to|thru)\s*$")
CORRECTION = re.compile(r"(?i)^(correction|update|amendment|erratum)\b")
STATUS = re.compile(r"(?i)^[^:]*\b(draft|unsigned|not (?:yet )?in force)\b[^:]*:\s*")
# Discourse markers and notice labels are not values.
STOP = {"Service", "Notice", "Note", "Heads", "Please", "Revised", "Change", "Calendar", "Log", "Draft",
        "Unsigned", *(m.capitalize() for m in MONTHS), *(w.capitalize() for w in WEEKDAYS)}


def _nearest(posted, month, day):
    days = []
    for year in (posted.year - 1, posted.year, posted.year + 1):
        try:
            days.append(date(year, month, day))
        except ValueError:
            pass
    return min(days, key=lambda d: abs((d - posted).days), default=None)


def normalize(m, posted):
    g = m.groupdict()
    if g["iso"]:
        return date.fromisoformat(g["iso"])
    for month, day, year in ((g["m1"], g["d1"], g["y1"]), (g["m2"], g["d2"], g["y2"])):
        if month:
            month, day = MONTHS.index(month.lower()) + 1, int(day)
            return date(int(year), month, day) if year else _nearest(posted, month, day)
    if g["n"]:
        n = int(g["n"]) if g["n"].isdigit() else NUMBERS[g["n"].lower()]
        n *= 7 if g["unit"].lower().startswith("week") else 1
        back = " ".join((g["dir"] or "").lower().split()) in (
            "ago", "back", "before today", "earlier", "before this notice", "prior to publication")
        return posted + timedelta(-n if back else n)
    if g["wd"]:
        forward = g["wdir"].lower() in ("this", "next", "coming")
        return next(posted + timedelta(k if forward else -k) for k in range(1, 8)
                    if (posted + timedelta(k if forward else -k)).weekday() == WEEKDAYS.index(g["wd"].lower()))
    if g["after2"] or g["before2"]:
        return posted + timedelta(2 if g["after2"] else -2)
    return posted + timedelta({"today": 0, "tomorrow": 1, "yesterday": -1}[g["word"].lower()])


def values(text):
    """Capitalised words that are not sentence-initial, a month, a weekday or 'Service'."""
    return [m[0] for m in re.finditer(r"\b[A-Z][a-z]+\b", text)
            if m.start() > 0 and text[:m.start()].rstrip()[-1:] != "." and m[0] not in STOP]


def read(text, posted, query):
    ref_day = ref_value = None
    status = STATUS.match(text)
    text = text[status.end():] if status else text
    body = text
    if CORRECTION.match(text) and ": " in text:
        head, body = text.split(": ", 1)
        day = DATE.search(head)
        ref_day = normalize(day, posted) if day else None
        named = values(head)
        ref_value = named[-1] if named and ref_day else None
    start = last = None
    for m in DATE.finditer(body):
        before = body[:m.start()]
        if END.search(before) and start is not None and last is None:
            last = normalize(m, posted)
        elif START.search(before) and start is None:
            start = normalize(m, posted)
    subject = re.search(r"Service \d+(?: annex)?", body)
    named = values(body)
    condition = re.search(r"\b(?!the\b|a\b)(\w+) shifts?\b", body)  # "night shift", not "the shift handover"
    return {"subject": subject[0] if subject else None,
            "relation": query.relation if query.relation in body else None,
            "value": named[0] if named else None, "valid_from": start or posted, "last_day": last,
            "condition": condition[1] if condition else None, "ref_day": ref_day, "ref_value": ref_value,
            "shift": None, "status": "draft" if status else None, "anchor": None, "offset": None}


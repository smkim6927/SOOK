"""Write TimelineGen records as natural-language notices.

Structured stories give every selector the effective day, end day, condition and correction link
as fields, so the Temporal Resolver is exact by construction. Here each record keeps only its
memory ID, posting day (the message timestamp) and a notice text; the gold and the fields stay in
the file for scoring and for the structure-oracle resolver.

The notice states every field, but in words: the effective day relative to the posting day
("in 5 days", "this Friday"), the end as a last day or a duration, and the corrected notice by
its posting day ("Correction to yesterday's notice about Elm"). Two phrasebooks share no
template or date form: `seen` is used for training splits, `unseen` tests whether a reader
generalises to new wording. `parse` reads both and must recover every field exactly; a reader
limited to the `seen` forms is the rule baseline.
"""
import argparse
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from random import Random
import re

from benchmarks.schema import read_episodes, write_episodes

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
NUMBERS = {2: "two", 3: "three", 4: "four"}


# --- date expressions --------------------------------------------------------------------------

def day_forms(day, posted, book):
    """Every expression in `book` that names `day` unambiguously, given the posting day."""
    delta = (day - posted).days
    forms = []
    if book == "seen":
        forms.append(f"{day.day} {MONTHS[day.month - 1]} {day.year}")
        forms.append({0: "today", 1: "tomorrow", -1: "yesterday"}.get(
            delta, f"in {delta} days" if delta > 0 else f"{-delta} days ago"))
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
        if m := re.fullmatch(r"in (\d+) days", text):
            return posted + timedelta(int(m[1]))
        if m := re.fullmatch(r"(\d+) days ago", text):
            return posted - timedelta(int(m[1]))
    if "unseen" not in books:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return date.fromisoformat(text)
    if (m := re.fullmatch(r"([A-Z][a-z]+) (\d{1,2})", text)) and m[1] in MONTHS:
        candidates = [date(posted.year + k, MONTHS.index(m[1]) + 1, int(m[2])) for k in (-1, 0, 1)]
        return min(candidates, key=lambda d: abs((d - posted).days))
    if (m := re.fullmatch(r"(this|last) ([A-Z][a-z]+)", text)) and m[2] in WEEKDAYS:
        step = 1 if m[1] == "this" else -1
        return next(posted + timedelta(step * k) for k in range(2, 7)
                    if (posted + timedelta(step * k)).weekday() == WEEKDAYS.index(m[2]))
    words = {v: k for k, v in NUMBERS.items()}
    if (m := re.fullmatch(r"(\w+) weeks (from now|back)", text)) and m[1] in words:
        return posted + timedelta(7 * words[m[1]] * (1 if m[2] == "from now" else -1))
    return {"the day after tomorrow": posted + timedelta(2),
            "the day before yesterday": posted - timedelta(2)}.get(text)


# --- notices -----------------------------------------------------------------------------------

TEMPLATES = {
    "seen": ("{ref}{subject} {relation}: {value}, effective {start}{end}{cond}.",
             "{ref}Notice: the {relation} for {subject} is {value} from {start}{end}{cond}."),
    "unseen": ("{ref}Heads up, the {relation} for {subject} will be {value} as of {start}{end}{cond}.",
               "{ref}Please note: {subject} uses {value} as its {relation} starting {start}{end}{cond}."),
}
END = {"seen": " through {last}", "unseen": " until {last} inclusive"}
COND = {"seen": " on {c} shifts", "unseen": ", {c} shift only"}
REF = {"seen": "Correction to the notice of {day} about {value}: ",
       "unseen": "Update to the {day} notice about {value}: "}


def render(record, target, book, rng):
    """`target` is the record this one corrects (or None)."""
    pick = lambda day: rng.choice(day_forms(day, record.recorded_at, book))  # noqa: E731
    ref = ""
    if target is not None:
        # "Update to the the day before yesterday notice" does not read.
        days = [d for d in day_forms(target.recorded_at, record.recorded_at, book) if not d.startswith("the ")]
        ref = REF[book].format(day=rng.choice(days), value=target.value)
    end = (END[book].format(last=pick(record.valid_until - timedelta(1)))
           if record.valid_until is not None else "")
    cond = COND[book].format(c=record.condition) if record.condition else ""
    return rng.choice(TEMPLATES[book]).format(ref=ref, subject=record.subject, relation=record.relation,
                                              value=record.value, start=pick(record.valid_from),
                                              end=end, cond=cond)


NOTICE = re.compile(
    r"(?:(?P<refkind>Correction to the notice of|Update to the) (?P<ref>.+?)(?: notice)? about (?P<refv>[A-Z]\w+): )?"
    r"(?:(?P<s1>Service \d+(?: annex)?) (?P<r1>[a-z ]+): (?P<v1>[A-Z]\w+), effective (?P<st1>.+?)"
    r"|Notice: the (?P<r2>[a-z ]+) for (?P<s2>Service \d+(?: annex)?) is (?P<v2>[A-Z]\w+) from (?P<st2>.+?)"
    r"|Heads up, the (?P<r3>[a-z ]+) for (?P<s3>Service \d+(?: annex)?) will be (?P<v3>[A-Z]\w+) as of (?P<st3>.+?)"
    r"|Please note: (?P<s4>Service \d+(?: annex)?) uses (?P<v4>[A-Z]\w+) as its (?P<r4>[a-z ]+) starting (?P<st4>.+?))"
    r"(?: (?:through|until) (?P<last>.+?)(?: inclusive)?)?(?:(?: on|,) (?P<cond>\w+) shifts?(?: only)?)?\.")
BOOK_OF_SHAPE = {"1": "seen", "2": "seen", "3": "unseen", "4": "unseen"}


def parse(text, posted, books=("seen", "unseen")):
    """Fields of one notice written in one of `books`, or None if its wording is not covered."""
    m = NOTICE.fullmatch(text)
    if m is None:
        return None
    shape = next(k for k in "1234" if m[f"s{k}"])
    if BOOK_OF_SHAPE[shape] not in books:
        return None
    fields = {"subject": m[f"s{shape}"], "relation": m[f"r{shape}"], "value": m[f"v{shape}"],
              "valid_from": read_day(m[f"st{shape}"], posted, books),
              "last_day": read_day(m["last"], posted, books) if m["last"] else None,
              "condition": m["cond"], "ref_day": None, "ref_value": m["refv"]}
    if m["ref"]:
        fields["ref_day"] = read_day(m["ref"], posted, books)
    if fields["valid_from"] is None or (m["last"] and fields["last_day"] is None) or \
            (m["ref"] and fields["ref_day"] is None):
        return None
    return fields


def narrate(episode, book, seed):
    rng = Random(f"narrate/{book}/{seed}/{episode.episode_id}")
    by_id = {r.memory_id: r for r in episode.records}
    for r in episode.records:
        if r.supersedes is None:
            continue
        target = by_id[r.supersedes]
        twins = [o for o in episode.records if o.subject == target.subject and o.relation == target.relation
                 and o.recorded_at == target.recorded_at and o.value == target.value]
        if len(twins) > 1:
            raise ValueError(f"{episode.episode_id}: the corrected notice is not identifiable by day and value")
    records = tuple(replace(r, text=render(r, by_id.get(r.supersedes), book, rng)) for r in episode.records)
    return replace(episode, source="timelinegen-nl", records=records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="structured TimelineGen folder")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=911)
    args = parser.parse_args(argv)
    for path in sorted(args.data.glob("*.jsonl")):
        books = ("seen",) if path.stem in ("train", "dev") else ("seen", "unseen")
        for book in books:
            name = path.stem if book == "seen" else f"{path.stem}-unseen"
            write_episodes(args.output / f"{name}.jsonl", (narrate(e, book, args.seed) for e in read_episodes(path)))
            print(f"{name}: {path}")


if __name__ == "__main__":
    main()

"""Paired retroactive worlds. Gold labels are authored here, independently of the selectors."""
from datetime import date, timedelta
from random import Random

from benchmarks.schema import Episode, MemoryRecord, Probe, Query
from benchmarks.timelinegen.stories import make_story

PLACES = ("Alder", "Birch", "Cedar", "Elm", "Fir", "Hazel", "Maple", "Pine", "Willow")
RELATIONS = ("pickup bay", "handover desk", "collection site", "delivery point")


def partition(families, seed):
    if families < 5:
        raise ValueError("use at least five families for train/dev/test")
    ids = list(range(families))
    Random(seed).shuffle(ids)
    n_hold = max(1, families // 5)
    return {n: ("test" if i < n_hold else "dev" if i < 2 * n_hold else "train")
            for i, n in enumerate(ids)}


def make_world(family, split, seed, crosses):
    rng = Random(f"{seed}/{family}")
    anchor = date(2020, 1, 1) + timedelta(days=rng.randrange(2400))
    subject = f"Service {family:04d}"
    relation = rng.choice(RELATIONS)
    old, new, night, extra = rng.sample(PLACES, 4)
    family_id = f"family-{family:04d}"
    world = f"{family_id}-{'early' if crosses else 'late'}"
    keys = ("original", "unrelated", "notice", "night", "correction", "archive", "return")
    identifiers = dict(zip(keys, rng.sample(range(1000, 9999), len(keys)), strict=True))
    ids = {key: f"m{n}" for key, n in identifiers.items()}

    def day(offset):
        return anchor + timedelta(days=offset)

    def record(key, value, start, written, end=None, revokes=None, condition=None, entity=subject):
        text = f"The {relation} for {entity} is {value}." + (f" Applies on {condition} shifts." if condition else "")
        return MemoryRecord(ids[key], entity, relation, value, text, day(start),
                            day(end) if end is not None else None, day(written),
                            ids.get(revokes), f"{family_id}/notice/{ids[key]}", condition)

    records = (
        record("original", old, 0, 0),
        record("unrelated", extra, 0, 4, entity=f"{subject} annex"),
        record("notice", new, 12, 8),
        record("night", night, 13, 12, end=15, condition="night"),
        record("correction", new, 9 if crosses else 11, 16, revokes="notice"),
        record("archive", old, 1, 17, end=3),
        record("return", old, 20, 19),
    )
    probes = []

    def ask(kind, valid, known, gold, *, switch=None, pair=None, react=False, condition=None):
        query = Query(f"{world}/q{len(probes):02d}",
                      f"As known on {day(known)}, what was the {relation} for {subject} on {day(valid)}?"
                      + (f" Use the {condition} shift." if condition else ""),
                      subject, relation, day(valid), day(known), condition)
        # Only explicitly competing, visible memories on this key are counted for leakage.
        target = ids[gold] if gold is not None else None
        stale = tuple(r.memory_id for r in records if r.subject == subject
                      and r.recorded_at <= query.known_at and r.memory_id != target)
        probes.append(Probe(query, kind, target, stale, switch, pair, react))

    # The as-known pair keeps valid time fixed and straddles the correction's arrival.
    ask("historical", 10, 15, "original", pair="correction")
    ask("revision", 10, 16, "correction" if crosses else "original", pair="correction")
    # The same bank and same observation cutoff serve all three switching queries.
    ask("current", 18, 18, "correction", switch="switch")
    ask("historical", 5, 18, "original", switch="switch", react=True)
    ask("current", 18, 18, "correction", switch="switch")
    ask("historical", 14, 18, "night", condition="night")
    ask("historical", 15, 18, "correction", condition="night")
    ask("unknown", -1, 18, None)
    ask("current", 20, 20, "return")
    return Episode(world, family_id, split, "timelinegen", records, tuple(probes))


def generate(families=30, seed=911, stories=None, heldout_stories=(), heldout_families=0):
    """Without `stories`, every family uses the fixed story above (the starter benchmark).

    With `stories`, each family draws one story type from `stories.py`, balanced within each
    split, and its own gaps. `heldout_families` more families with `heldout_stories` form a
    separate "heldout" split whose story types never occur in train, dev or test.
    """
    assignment = partition(families, seed)
    if not stories:
        if heldout_families:
            raise ValueError("held-out story families need --stories")
        for number, split in sorted(assignment.items()):
            for crosses in (True, False):
                yield make_world(number, split, seed, crosses)
        return
    if heldout_families and not heldout_stories:
        raise ValueError("held-out families need held-out story types")
    if set(stories) & set(heldout_stories):
        raise ValueError("a held-out story type must not occur in train, dev or test")
    plan = {}
    for split in ("train", "dev", "test"):
        members = sorted(n for n, s in assignment.items() if s == split)
        Random(f"{seed}/stories/{split}").shuffle(members)
        plan.update({n: (split, stories[i % len(stories)]) for i, n in enumerate(members)})
    plan.update({families + i: ("heldout", heldout_stories[i % len(heldout_stories)])
                 for i in range(heldout_families)})
    for number, (split, story) in sorted(plan.items()):
        for crosses in (True, False):
            yield make_story(f"family-{number:04d}", story, seed, crosses, split)

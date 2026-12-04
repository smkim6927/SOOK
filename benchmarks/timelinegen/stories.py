"""TimelineGen stories with sampled date gaps, vocabulary and probe order.

The fixed generator (`generator.make_world`) places every record and probe on the same day
offsets, so every family repeats one story. Here each family draws a story type and its own
gaps. Every story keeps the paired control of the fixed generator: one world where the
correction reaches back past the as-known question's day (`early`) and one where it does not
(`late`). Gold IDs are authored with the story, never computed by a selector.

  retro        the fixed story (retroactive correction, conditional exception, return)
  chain        retro + a second correction that revokes the first correction
  distractors  retro + same-subject other-relation and other-subject same-relation records
  postpone     the correction moves the effective day later; a pair asks between the two days
  unlinked     a later notice restates the same effective day without a `supersedes` link

Besides the switching triplet and the as-known pair, each story has two valid-time pairs at one
cutoff: the conditional exception's last day against the first day after it, and the day before
the first record (abstain) against the first record's day.
"""
from datetime import date, timedelta
from random import Random

from benchmarks.schema import Episode, MemoryRecord, Probe, Query

PLACES = ("Alder", "Birch", "Cedar", "Elm", "Fir", "Hazel", "Maple", "Pine", "Willow",
          "Aspen", "Beech", "Larch", "Rowan", "Spruce", "Yew")
RELATIONS = ("pickup bay", "handover desk", "collection site", "delivery point",
             "loading dock", "return counter")
CONDITIONS = ("night", "weekend", "holiday")
STORIES = ("retro", "chain", "distractors", "postpone", "unlinked")


class World:
    def __init__(self, family_id, story, seed, crosses, source):
        self.rng = Random(f"stories/{story}/{seed}/{family_id}/{crosses}")
        self.anchor = date(2020, 1, 1) + timedelta(days=self.rng.randrange(2400))
        self.subject = f"Service {family_id.rsplit('-', 1)[1]}"
        self.relation = self.rng.choice(RELATIONS)
        self.family_id = family_id
        self.world = f"{family_id}-{'early' if crosses else 'late'}"
        self.source = source
        self.ids = {}
        self.records = []
        self.blocks = []  # probe blocks; blocks at one cutoff may be reordered

    def day(self, offset):
        return self.anchor + timedelta(days=offset)

    def add(self, key, value, start, written, end=None, revokes=None, condition=None,
            subject=None, relation=None):
        used = set(self.ids.values())
        while (memory_id := f"m{self.rng.randrange(1000, 99999)}") in used:
            pass
        self.ids[key] = memory_id
        subject = subject or self.subject
        relation = relation or self.relation
        text = f"The {relation} for {subject} is {value}." + (f" Applies on {condition} shifts." if condition else "")
        self.records.append(MemoryRecord(memory_id, subject, relation, value, text, self.day(start),
                                         self.day(end) if end is not None else None, self.day(written),
                                         self.ids.get(revokes), f"{self.family_id}/notice/{memory_id}",
                                         condition))

    def block(self, *probes):
        """Each probe is (kind, valid, known, gold key, options); one block shares its order."""
        self.blocks.append(probes)

    def episode(self, split, shuffle):
        if shuffle:
            # Keep observation time nondecreasing; reorder whole blocks that share a cutoff.
            self.rng.shuffle(self.blocks)
            self.blocks.sort(key=lambda b: (b[0][2], b[-1][2]))
        probes = []
        for kind, valid, known, gold, options in (p for b in self.blocks for p in b):
            condition = options.get("condition")
            query = Query(f"{self.world}/q{len(probes):02d}",
                          f"As known on {self.day(known)}, what was the {self.relation} for {self.subject} "
                          f"on {self.day(valid)}?" + (f" Use the {condition} shift." if condition else ""),
                          self.subject, self.relation, self.day(valid), self.day(known), condition)
            target = self.ids[gold] if gold is not None else None
            # Only explicitly competing, visible memories on this key are counted for leakage.
            stale = tuple(r.memory_id for r in self.records if r.subject == self.subject
                          and r.recorded_at <= query.known_at and r.memory_id != target)
            probes.append(Probe(query, kind, target, stale, options.get("switch"), options.get("pair"),
                                options.get("react", False), options.get("vpair")))
        return Episode(self.world, self.family_id, split, self.source, tuple(self.records), tuple(probes))


def q(kind, valid, known, gold, **options):
    return kind, valid, known, gold, options


def retro(w, crosses, *, postpone=False, distractors=False):
    """The fixed story with sampled gaps. Returns offsets that `chain` extends."""
    rng = w.rng
    old, new, night, extra = rng.sample(PLACES, 4)
    cond = rng.choice(CONDITIONS)
    a1 = 2 + rng.randint(0, 3)            # archive covers [1, a1)
    h = a1 + rng.randint(0, 3)            # history-only day
    v = h + rng.randint(2, 6)             # as-known pair's valid day
    e = v + rng.randint(2, 5)             # announced effective day
    n = rng.randint(1, v)                 # announcement arrives
    night_from, night_end = e + 1, e + 1 + rng.randint(2, 4)
    if postpone:
        c = rng.randint(e + 1, night_end)
    else:
        c = rng.randint(h + 1, v) if crosses else rng.randint(v + 1, e - 1)
    k = rng.randint(v + 1, e + 5)         # correction arrives
    t = max(night_end, k + 1) + rng.randint(1, 3)
    r = t + rng.randint(2, 4)
    w.add("original", old, 0, 0)
    w.add("unrelated", extra, 0, rng.randint(1, t), subject=f"{w.subject} annex")
    w.add("notice", new, e, n)
    w.add("night", night, night_from, e, end=night_end, condition=cond)
    w.add("correction", new, c, k, revokes="notice")
    w.add("archive", old, 1, k + 1, end=a1)
    w.add("return", old, r, r - 1)
    if distractors:
        others = [p for p in PLACES if p not in (old, new, night, extra)]
        for i, rel in enumerate(rel for rel in RELATIONS if rel != w.relation):
            w.add(f"other_rel{i}", others[i], rng.randint(0, h), rng.randint(0, t), relation=rel)
        for i in range(3):
            w.add(f"other_subject{i}", others[5 + i], rng.randint(0, e), rng.randint(0, t),
                  subject=f"Service {rng.randrange(10000, 20000):05d}")
    applied = "correction" if c <= v else "original"
    if postpone:
        m = rng.randint(e, c - 1)  # between the announced and the corrected effective day
        w.block(q("historical", v, k - 1, "original", pair="correction"),
                q("historical", m, k - 1, "notice", pair="postponed"),
                q("revision", v, k, applied, pair="correction"),
                q("revision", m, k, "original", pair="postponed"))
    else:
        w.block(q("historical", v, k - 1, "original", pair="correction"),
                q("revision", v, k, applied, pair="correction"))
    now = "correction" if c <= t else "original"
    w.block(q("current", t, t, now, switch="switch"),
            q("historical", h, t, "original", switch="switch", react=True),
            q("current", t, t, now, switch="switch"))
    w.block(q("historical", night_end - 1, t, "night", condition=cond, vpair="condition"),
            q("historical", night_end, t, "correction" if c <= night_end else "original",
              condition=cond, vpair="condition"))
    w.block(q("unknown", -rng.randint(1, 30), t, None, vpair="start"),
            q("historical", 0, t, "original", vpair="start"))
    w.block(q("current", r, r, "return"))
    return dict(v=v, h=h, t=t, r=r, values={old, new, night, extra}, applied=applied)


def chain(w, crosses):
    o = retro(w, crosses)
    rng = w.rng
    newer = next(p for p in PLACES if p not in o["values"])
    crosses2 = rng.random() < .5
    c2 = rng.randint(o["h"] + 1, o["v"]) if crosses2 else rng.randint(o["v"] + 1, o["t"])
    k2 = o["r"] + rng.randint(1, 3)
    w.add("correction2", newer, c2, k2, revokes="correction")
    w.block(q("historical", o["v"], k2 - 1, o["applied"], pair="correction2"),
            q("revision", o["v"], k2, "correction2" if c2 <= o["v"] else "original", pair="correction2"))
    # The return (from r) outranks both corrections after r, so the current probe sits at t.
    w.block(q("current", o["t"], k2, "correction2", switch="switch2"),
            q("historical", o["h"], k2, "original", switch="switch2", react=True),
            q("current", o["t"], k2, "correction2", switch="switch2"))


def unlinked(w, crosses):
    """`crosses`: the restatement arrives before (early) or after (late) its effective day."""
    rng = w.rng
    old, first, second, extra = rng.sample(PLACES, 4)
    e = rng.randint(6, 12)
    n1 = rng.randint(1, e - 2)
    n2 = rng.randint(n1 + 1, e) if crosses else rng.randint(e + 1, e + 6)
    h = rng.randint(1, e - 1)
    v = e + rng.randint(0, 4)
    w.add("original", old, 0, 0)
    w.add("unrelated", extra, 0, rng.randint(1, n2), subject=f"{w.subject} annex")
    w.add("first", first, e, n1)
    w.add("second", second, e, n2)  # same key and effective day, later assertion, no link
    w.block(q("historical", v, n2 - 1, "first", pair="restated"),
            q("revision", v, n2, "second", pair="restated"))
    w.block(q("current", v, n2, "second", switch="switch"),
            q("historical", h, n2, "original", switch="switch", react=True),
            q("current", v, n2, "second", switch="switch"))
    w.block(q("unknown", -rng.randint(1, 30), n2, None, vpair="start"),
            q("historical", 0, n2, "original", vpair="start"))


def make_story(family_id, story, seed, crosses, split, *, source="timelinegen", shuffle=True):
    w = World(family_id, story, seed, crosses, source)
    if story in ("retro", "distractors", "postpone"):
        retro(w, crosses, postpone=story == "postpone", distractors=story == "distractors")
    elif story == "chain":
        chain(w, crosses)
    elif story == "unlinked":
        unlinked(w, crosses)
    else:
        raise ValueError(f"unknown story {story}")
    return w.episode(split, shuffle)

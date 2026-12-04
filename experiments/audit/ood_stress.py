"""Score every method on hand-authored timelines outside the fixed TimelineGen template.

TimelineGen places every record and query on the same day offsets in every family, so dev and
test repeat the training structure exactly. Each scenario here keeps the record schema but
changes the structure. Gold IDs are authored per scenario, never computed by a selector.

  jitter       same story as TimelineGen with randomized gaps, condition names and relations
  chain        jitter + a second correction that revokes the first correction
  postpone     the correction moves the effective date later (C > E); one pair asks between E and C
  unlinked     a later announcement for the same effective date with no `supersedes` link
               (transaction-time precedence: the later assertion for the same valid time wins)
  distractors  jitter + same-subject other-relation and other-subject same-relation records

The gate is trained on the original TimelineGen train split (seed 911), exactly as the starter.

PYTHONPATH=src:. python experiments/audit/ood_stress.py [--families 30]
"""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path
from random import Random

from baselines.selectors import BASELINES
from benchmarks.schema import Episode, MemoryRecord, Probe, Query, write_episodes
from benchmarks.timelinegen.generator import generate
from benchmarks.timelinegen.validator import validate_split
from evaluation.metrics import summarize
from evaluation.runner import run_episode
from sook.training import train

PLACES = ("Alder", "Birch", "Cedar", "Elm", "Fir", "Hazel", "Maple", "Pine", "Willow",
          "Aspen", "Beech", "Larch", "Rowan", "Spruce", "Yew")
RELATIONS = ("pickup bay", "handover desk", "collection site", "delivery point",
             "loading dock", "return counter")  # last two never appear in TimelineGen
CONDITIONS = ("night", "weekend", "holiday")
SCENARIOS = ("jitter", "chain", "postpone", "unlinked", "distractors")


class World:
    def __init__(self, family, scenario, seed, crosses):
        self.rng = Random(f"ood/{scenario}/{seed}/{family}/{crosses}")
        rng = self.rng
        self.anchor = date(2020, 1, 1) + timedelta(days=rng.randrange(2400))
        self.subject = f"Service {family:04d}"
        self.relation = rng.choice(RELATIONS)
        self.family_id = f"ood-{scenario}-{family:04d}"
        self.world = f"{self.family_id}-{'early' if crosses else 'late'}"
        self.ids = {}
        self.used = set()
        self.records = []
        self.probes = []

    def day(self, offset):
        return self.anchor + timedelta(days=offset)

    def add(self, key, value, start, written, end=None, revokes=None, condition=None,
            subject=None, relation=None):
        n = self.rng.randrange(1000, 99999)
        while n in self.used:
            n = self.rng.randrange(1000, 99999)
        self.used.add(n)
        self.ids[key] = f"m{n}"
        subject = subject or self.subject
        relation = relation or self.relation
        text = f"The {relation} for {subject} is {value}." + (f" Applies on {condition} shifts." if condition else "")
        self.records.append(MemoryRecord(self.ids[key], subject, relation, value, text, self.day(start),
                                         self.day(end) if end is not None else None, self.day(written),
                                         self.ids.get(revokes), f"{self.family_id}/notice/{self.ids[key]}",
                                         condition))

    def ask(self, kind, valid, known, gold, *, switch=None, pair=None, react=False, condition=None):
        query = Query(f"{self.world}/q{len(self.probes):02d}",
                      f"As known on {self.day(known)}, what was the {self.relation} for {self.subject} "
                      f"on {self.day(valid)}?" + (f" Use the {condition} shift." if condition else ""),
                      self.subject, self.relation, self.day(valid), self.day(known), condition)
        target = self.ids[gold] if gold is not None else None
        stale = tuple(r.memory_id for r in self.records if r.subject == self.subject
                      and r.recorded_at <= query.known_at and r.memory_id != target)
        self.probes.append(Probe(query, kind, target, stale, switch, pair, react))

    def episode(self):
        return Episode(self.world, self.family_id, "test", "ood", tuple(self.records), tuple(self.probes))


def base_story(w, crosses, *, postpone=False, distractors=False):
    """TimelineGen's story with random gaps. Returns the offsets later scenarios extend."""
    rng = w.rng
    old, new, night, extra, *_ = rng.sample(PLACES, 6)
    cond = rng.choice(CONDITIONS)
    a1 = 1 + rng.randint(1, 4)            # archive covers [1, a1)
    h = a1 + rng.randint(0, 3)            # history-only day
    q = h + rng.randint(2, 6)             # bitemporal valid day
    e = q + rng.randint(2, 5)             # announced effective day
    n = rng.randint(1, q)                 # announcement arrives
    g6 = rng.randint(2, 4)
    night_from, night_end = e + 1, e + 1 + g6
    if postpone:
        c = rng.randint(e + 1, night_end)
    else:
        c = rng.randint(h + 1, q) if crosses else rng.randint(q + 1, e - 1)
    k = rng.randint(q + 1, e + 5)         # correction arrives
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
            w.add(f"other_subj{i}", others[5 + i], rng.randint(0, e), rng.randint(0, t),
                  subject=f"Service {rng.randrange(10000, 20000):05d}")
    # The as-known pair keeps valid time fixed and straddles the correction's arrival.
    w.ask("historical", q, k - 1, "original", pair="correction")
    if postpone:
        # Between the announced and the corrected effective day: notice until the correction arrives.
        m = rng.randint(e, c - 1)
        w.ask("historical", m, k - 1, "notice", pair="postponed")
    w.ask("revision", q, k, "correction" if (not postpone and c <= q) else "original", pair="correction")
    if postpone:
        w.ask("revision", m, k, "original", pair="postponed")
    w.ask("current", t, t, "correction" if c <= t else "original", switch="switch")
    w.ask("historical", h, t, "original", switch="switch", react=True)
    w.ask("current", t, t, "correction" if c <= t else "original", switch="switch")
    w.ask("historical", night_end - 1, t, "night", condition=cond)
    w.ask("historical", night_end, t, "correction" if c <= night_end else "original", condition=cond)
    w.ask("unknown", -1, t, None)
    w.ask("current", r, r, "return")
    return dict(q=q, h=h, t=t, r=r, places=(old, new))


def make(family, scenario, seed, crosses):
    w = World(family, scenario, seed, crosses)
    if scenario in ("jitter", "postpone", "distractors"):
        base_story(w, crosses, postpone=scenario == "postpone", distractors=scenario == "distractors")
    elif scenario == "chain":
        o = base_story(w, crosses)
        rng = w.rng
        newer = next(p for p in PLACES if p not in o["places"] and p not in {r.value for r in w.records})
        crosses2 = rng.random() < .5
        c2 = rng.randint(o["h"] + 1, o["q"]) if crosses2 else rng.randint(o["q"] + 1, o["t"])
        k2 = o["r"] + rng.randint(1, 3)
        w.add("correction2", newer, c2, k2, revokes="correction")
        first = "correction" if any(p.kind == "revision" and p.gold_id == w.ids["correction"]
                                    for p in w.probes) else "original"
        w.ask("historical", o["q"], k2 - 1, first, pair="correction2")
        w.ask("revision", o["q"], k2, "correction2" if c2 <= o["q"] else "original", pair="correction2")
        # Return (from r) outranks both corrections after r, so the current probe sits at t.
        w.ask("current", o["t"], k2, "correction2", switch="switch2")
        w.ask("historical", o["h"], k2, "original", switch="switch2", react=True)
        w.ask("current", o["t"], k2, "correction2", switch="switch2")
    elif scenario == "unlinked":
        rng = w.rng
        old, first, second, extra = rng.sample(PLACES, 4)
        e = rng.randint(6, 12)
        n1 = rng.randint(1, e - 2)
        n2 = rng.randint(n1 + 1, e + 6)
        h = rng.randint(1, e - 1)
        v = e + rng.randint(0, 4)
        w.add("original", old, 0, 0)
        w.add("unrelated", extra, 0, rng.randint(1, n2), subject=f"{w.subject} annex")
        w.add("first", first, e, n1)
        w.add("second", second, e, n2)  # same key and effective day, later assertion, no link
        w.ask("historical", v, n2 - 1, "first", pair="restated")
        w.ask("revision", v, n2, "second", pair="restated")
        w.ask("current", v, n2, "second", switch="switch")
        w.ask("historical", h, n2, "original", switch="switch", react=True)
        w.ask("current", v, n2, "second", switch="switch")
        w.ask("unknown", -1, n2, None)
    else:
        raise ValueError(scenario)
    return w.episode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", type=int, default=30)
    parser.add_argument("--seed", type=int, default=911)
    parser.add_argument("--output", type=Path, default=Path("experiments/runs/audit/ood"))
    args = parser.parse_args()
    gate = train([e for e in generate(30, 911) if e.split == "train"], seed=911)
    methods = [*BASELINES, "sook_gate", "oracle"]
    keys = ("evidence_accuracy", "answer_accuracy", "suppression_leakage", "historical_recall",
            "reactivation_accuracy", "bitemporal_paired_accuracy")
    report = {}
    for scenario in SCENARIOS:
        episodes = [make(f, scenario, args.seed, crosses) for f in range(args.families) for crosses in (True, False)]
        validate_split(episodes)
        write_episodes(args.output / f"{scenario}.jsonl", episodes)
        print(f"\n== {scenario}: {len(episodes)} episodes, {sum(len(e.probes) for e in episodes)} queries, "
              f"max visible records {max(len(e.records) for e in episodes)}")
        print(f"{'method':18} " + " ".join(f"{k.split('_')[0][:9]:>10}" for k in keys))
        report[scenario] = {}
        for method in methods:
            rows = [row for ep in episodes for row in run_episode(ep, method, gate if method == "sook_gate" else None)]
            s = summarize(rows)
            report[scenario][method] = s
            print(f"{method:18} " + " ".join(f"{s[k]['hits']:>5}/{s[k]['n']:<4}" for k in keys))
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

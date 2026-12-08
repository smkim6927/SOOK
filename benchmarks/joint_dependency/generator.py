"""SOOK-JTD case generator: presets L1-L6, controlled factor sweeps, splits and counterfactual twins.

A case is a subsidy file: dated events, rules (threshold `gate`, `rate`, `cap`, clawback
`penalty`) with 2-5 dated versions, clauses on versions (transitional: listed events dated before
the version starts; exemption: another rule's threshold met), an optional lenity clause on the
penalty rule, corrections and a question with an optional information cutoff. Every factor below
is measured on the finished case (`measure`) and, in sweeps, must equal the configuration:

  events      number of events (2-20); events no rule reads are distractors
  rules       number of rules (1-5)
  versions    versions per rule (2-5)
  depth       longest chain of exemption dependencies between rules
  order       interaction order k: max over rules of the distinct inputs its own version selection
              reads (anchor event, clause events, lenity event, referenced rules' conditions)
  exceptions  clauses (transitional + exemption + lenity); a compound transitional counts once
  corrections correction records
  missing     events whose date is absent (round(rate x events), chosen uniformly)

Interaction order is controlled, not only counted. A rule of order k reads its anchor, any
referenced rule and lenity event, and one compound transitional clause listing the remaining
inputs as events ("all listed events before the version starts"; k - 1 events when the anchor is
the only other input). The compound clause is, on the first rule with k inputs, the transitional
clause listing the most events, if exactly one does (`compound_clause`; when it lists one event,
single-event clauses on other versions may list the same one, and the status is left undefined;
likewise if a listed event has another role for the rule, such as anchoring a rule an exemption
references, since its pivotality would then not be the clause's). Left alone, it fires less often as k grows, so a
heuristic that ignores clauses would look better at high k. Wherever k is the variable under study
(the order sweep and held-out k = 3-4), the draw is kept only if that clause was evaluated and is
`fires` (every listed event before the start) or a `near_miss` (exactly one is not), alternating
by index, and the predicted events are pivotal: moving one across the version start changes the
rule's version for every listed event if fires, for exactly the late one if near_miss (a lenity
override or an unknown date can mask the clause; such draws get status None). The status is
recorded as factors["compound"] in every case, twins included, for stratified reporting.
scripts/validate_jtd.py re-checks status and pivotality with the independent checker.

Generation draws a structure, dates and values from a seeded RNG, derives gold with the resolver,
keeps the draw only if the level's feature is exercised (half of each level's cases where it
changes the answer, half where it is present but does not, by index parity), re-derives every
label with the independent checker and requires the text views to read back.
"""
from bisect import bisect_right
import copy
from dataclasses import asdict, dataclass, replace
from datetime import date
from random import Random

from benchmarks.joint_dependency.checker import check
from benchmarks.joint_dependency.render import readback
from benchmarks.joint_dependency.resolver import day, derive, iso, key, outputs, resolve, satisfied, snapshot

CORE = ("filed", "approved", "signed", "executed", "violation", "settled", "adjudicated")  # process order
DISTRACTORS = ("inspected", "notified", "hearing", "amended", "paid", "audited", "reported", "objected",
               "reviewed", "visited", "registered", "renewed", "suspended")
TYPES = CORE + DISTRACTORS
CLAUSE_EVENTS = ("filed", "approved", "signed", "executed", "settled")
# Procedural steps a compound transitional clause may also list. They have no fixed place in the
# process, so an order-k clause can fire for any k (with CORE events only, k - 1 events earlier
# than the anchor rarely exist).
CLAUSE_EXTRA = ("registered", "reviewed", "inspected", "notified", "audited")
POLICIES = {"gate": ("filed", "approved", "signed"), "rate": ("filed", "approved", "signed", "executed"),
            "cap": ("filed", "approved", "signed", "executed"), "penalty": ("violation",)}
HELDOUT_PAIRS = (("gate", "signed"), ("rate", "executed"), ("cap", "filed"))  # never in train/dev/test_iid
GATE_FACTS = ("score", "staff", "years")
LEVELS = ("L1", "L2", "L3", "L4", "L5", "L6")
STRUCTURAL = ("events", "rules", "versions", "depth", "order", "exceptions", "corrections", "missing", "kinds",
              "penalty", "lenity", "as_known")
ATTEMPTS = 2000


class Infeasible(Exception):
    """The sampled structure cannot meet the configuration; draw again."""


@dataclass(frozen=True)
class Config:
    rules: int = 2
    events: int = 6
    versions: int = 3
    depth: int = 0
    order: int = 2
    exceptions: int = 1
    corrections: int = 0
    missing: float = 0.0
    penalty: bool = False
    lenity: bool = False
    as_known: bool = False
    pairing: str = "seen"     # seen | heldout (at least one held-out kind:anchor pair) | any
    retro: float = 0.25       # chance a later version is promulgated after it takes effect
    kinds: tuple = ()         # fixed rule kinds (sweeps); empty: drawn
    # release v2 only (benchmarks/joint_dependency/logic.py); the defaults reproduce v1 draw for draw
    version: int = 1
    ops: tuple = ()           # operators the compound clause may take (any needs 2 events, at_least 3)
    dep_op: str = ""          # operator put on a clause of a rule the focal rule depends on
    epoch: int = 2019         # first year dates are drawn from
    distractors: int = -1     # events no rule reads (>= 0: events = read events + distractors)


BASE = Config()
V2_FIELDS = ("version", "ops", "dep_op", "epoch", "distractors")
SWEEPS = {
    "events": (BASE, (2, 4, 6, 8, 12, 16, 20)),
    "order": (replace(BASE, events=8), (2, 3, 4, 5)),
    "depth": (Config(rules=4, events=6, order=2, exceptions=3, kinds=("gate", "gate", "gate", "rate")), (0, 1, 2, 3)),
    "versions": (BASE, (2, 3, 4, 5)),
    "exceptions": (Config(rules=3, events=6, order=2, kinds=("gate", "rate", "cap")), (1, 2, 3, 4)),
    "corrections": (BASE, (0, 1, 2, 3)),
    "missing": (replace(BASE, events=10), (0.0, 0.1, 0.2, 0.3, 0.5)),
}


def preset(level, rng, heldout=None):
    """Configuration of one case of a level. heldout: None, "order" (k 3-4) or "pairing"."""
    pairing = "heldout" if heldout == "pairing" else "seen"
    high = heldout == "order"
    versions = rng.randint(2, 5)
    missing = rng.choice((0.0, 0.0, 0.0, 0.15, 0.25))
    if level in ("L1", "L2"):
        return Config(rules=1, events=rng.randint(2, 4), versions=versions, order=1, exceptions=0, pairing=pairing,
                      as_known=level == "L2", retro=0.6 if level == "L2" else 0.25)
    if level == "L3":
        return Config(rules=rng.randint(2, 3), events=rng.randint(3, 8), versions=versions, order=1, exceptions=0,
                      missing=missing, pairing=pairing)
    penalty = rng.random() < (0.5 if level == "L4" else 0.3)
    depth = 0 if level == "L4" else rng.randint(1, 2)
    order = rng.randint(3, 4) if high else 2
    focal_inputs = 1 + (depth > 0) + (penalty and depth == 0)
    least = depth + penalty + (order > focal_inputs)
    return Config(rules=rng.randint(1, 2) if level == "L4" else rng.randint(3, 5), events=rng.randint(3, 10),
                  versions=versions, depth=depth, order=order, exceptions=least + rng.randint(0, 1),
                  corrections=rng.randint(1, 2) if level == "L6" else 0, missing=missing, penalty=penalty,
                  lenity=penalty, pairing=pairing)


# --- structure ---------------------------------------------------------------------------------

def rule_kinds(cfg, rng):
    plain = cfg.rules - cfg.penalty
    if cfg.kinds:
        kinds = list(cfg.kinds)
    elif plain == 1 and not cfg.depth:
        kinds = [rng.choice(("gate", "rate", "cap"))]
    else:
        kinds = ["gate"] * cfg.depth
        for kind in ("rate", "cap", "gate", "gate", "gate"):
            if len(kinds) < plain and (kind != "gate" or kinds.count("gate") < 3):
                kinds.append(kind)
    kinds += ["penalty"] * (cfg.penalty and "penalty" not in kinds)
    if len(kinds) != cfg.rules or kinds.count("gate") > 3:
        raise Infeasible
    rng.shuffle(kinds)
    return kinds


def anchor_types(kinds, cfg, rng):
    seen = lambda i: [t for t in POLICIES[kinds[i]] if (kinds[i], t) not in HELDOUT_PAIRS]  # noqa: E731
    options = [list(POLICIES[k]) if cfg.pairing == "any" else seen(i) for i, k in enumerate(kinds)]
    if cfg.pairing == "heldout":
        slots = [i for i, k in enumerate(kinds) if any(k == h for h, _ in HELDOUT_PAIRS)]
        if not slots:
            raise Infeasible
        pick = rng.choice(slots)
        options[pick] = [t for t in POLICIES[kinds[pick]] if (kinds[pick], t) in HELDOUT_PAIRS]
    chosen = []
    for opts in options:
        chosen.append(rng.choice([t for t in opts if t not in chosen] or opts))
    return chosen


def clause_specs(kinds, anchors, cfg, rng):
    """Clause specs per rule meeting depth, order and exceptions exactly, and the events read."""
    n = len(kinds)
    specs, inputs = [[] for _ in kinds], [{t} for t in anchors]
    lenity = None
    if cfg.lenity:
        if "penalty" not in kinds:
            raise Infeasible
        lenity = kinds.index("penalty")
        inputs[lenity].add("adjudicated")
    if cfg.depth:
        gates = [i for i, k in enumerate(kinds) if k == "gate"]
        rng.shuffle(gates)
        chain = gates[:cfg.depth]
        rest = [i for i in range(n) if i not in chain]
        if len(chain) < cfg.depth or not rest:
            raise Infeasible
        chain.append(rng.choice([i for i in rest if kinds[i] != "gate"] or rest))
        for prev, cur in zip(chain, chain[1:]):
            specs[cur].append({"type": "exemption", "rule": prev})
            inputs[cur].add(("rule", prev))
        focal, refs = chain[-1], chain[:-1]
    else:
        focal, refs = (lenity if lenity is not None else rng.randrange(n)), []
    present = set(anchors) | ({"adjudicated"} if lenity is not None else set())
    budget, slots = cfg.exceptions - cfg.depth - cfg.lenity, cfg.versions - 1
    need = cfg.order - len(inputs[focal])
    if budget < 0 or need < 0 or any(len(s) > slots for s in specs):
        raise Infeasible
    compound = []
    if need:
        # Events that can precede the focal anchor, so the clause can both fire and narrowly miss, and
        # that nothing else the focal rule depends on reads (so their pivotality is the clause's).
        earlier = [t for t in CLAUSE_EVENTS if CORE.index(t) < CORE.index(anchors[focal])]
        taken = inputs[focal] | {anchors[i] for i in refs} | ({"adjudicated"} if lenity in refs else set())
        pool = [t for t in earlier + list(CLAUSE_EXTRA) if t not in taken]
        rng.shuffle(pool)
        pool.sort(key=lambda t: (t not in earlier, t not in present))
        if not budget or len(pool) < need or len(specs[focal]) >= slots:
            raise Infeasible
        compound = pool[:need]
        rng.shuffle(compound)  # listing order must not tell which event is late
        spec = {"type": "transitional", "events": compound}
        if cfg.ops:
            fits = [o for o in cfg.ops if {"any": 2, "at_least": 3}.get(o, 1) <= len(compound)]
            if not fits:
                raise Infeasible
            spec["op"] = rng.choice(fits)
            if spec["op"] == "at_least":
                spec["min"] = rng.randint(2, len(compound) - 1)
        specs[focal].append(spec)
        inputs[focal].update(compound)
        present.update(pool[:need])
        budget -= 1
    for n_extra in range(budget):
        options = []
        for i in range(n):
            if len(specs[i]) >= slots or (cfg.dep_op and n_extra == 0 and i not in refs):
                continue
            options += [(i, t) for t in CLAUSE_EVENTS if t != anchors[i]
                        and (t in inputs[i] or len(inputs[i]) < cfg.order)
                        and not (t in compound and (i == focal or i in refs))]
        if not options:
            raise Infeasible
        i, t = rng.choice([o for o in options if o[1] in present] or options)
        specs[i].append({"type": "transitional", "events": [t]})
        if cfg.dep_op and n_extra == 0:
            specs[i][-1]["op"] = cfg.dep_op
        inputs[i].add(t)
        present.add(t)
    if max(len(s) for s in inputs) != cfg.order or (cfg.dep_op and not (budget and refs)):
        raise Infeasible
    return specs, lenity, present


def value_pool(kind, fact, value, base):
    if kind == "gate":
        lo, hi, step, spread = {"score": (40, 100, 5, 20), "staff": (1, 80, 1, 12), "years": (0, 30, 1, 6)}[fact]
        return [v for v in range(lo, hi + 1, step) if abs(v - value) <= spread]
    if kind == "rate":
        return list(range(30, 91, 10))
    if kind == "cap":
        return list(range(-(-base * 2 // 1000) * 100, base * 9 // 10 + 1, 100))
    return list(range(10, 101, 10))


def build(cfg, rng):
    """One case input for `cfg`; raises Infeasible when the draw cannot meet it."""
    kinds = rule_kinds(cfg, rng)
    anchors = anchor_types(kinds, cfg, rng)
    specs, lenity, needed = clause_specs(kinds, anchors, cfg, rng)
    if len(needed) > cfg.events:
        raise Infeasible
    extra = rng.sample(sorted(set(TYPES) - needed), cfg.events - len(needed) if cfg.distractors < 0 else cfg.distractors)
    types = sorted(needed | set(extra), key=TYPES.index)
    ids = {t: f"E{i}" for i, t in enumerate(types, 1)}
    hidden, t = {}, date(cfg.epoch, 1, 1).toordinal() + rng.randrange(5 * 365)
    for typ in CORE:
        if typ in types:
            t += rng.randint(10, 120)
            hidden[typ] = t
    lo, hi = min(hidden.values()), max(hidden.values())
    for typ in types:
        hidden.setdefault(typ, rng.randint(lo - 30, hi + 30))
    recorded = {typ: hidden[typ] + rng.randint(0, 40 if cfg.as_known else 14) for typ in types}
    facts = {"base": 100 * rng.randint(10, 90)}
    gate_facts = iter(rng.sample(GATE_FACTS, 3))
    rules, clause_ids, floor = [], iter(range(1, 100)), min(hidden.values()) - 150
    for i, kind in enumerate(kinds):
        fact = next(gate_facts) if kind == "gate" else None
        if fact:
            facts[fact] = rng.randint(*{"score": (50, 95), "staff": (1, 60), "years": (0, 20)}[fact])
        reads = [anchors[i]] + [e for s in specs[i] if s["type"] == "transitional" for e in s["events"]]
        reads += ["adjudicated"] if lenity == i else []
        lo_i, hi_i = min(hidden[e] for e in reads) - 120, max(hidden[e] for e in reads) + 60
        froms = [floor - rng.randint(30, 365)] + sorted(rng.sample(range(lo_i, hi_i), cfg.versions - 1))
        proms = []
        for j, f in enumerate(froms):
            p = f + rng.randint(1, 60) if j and rng.random() < cfg.retro else f - rng.randint(0, 90)
            proms.append(max(p, proms[-1] + 1) if proms else p)
        values = rng.sample(value_pool(kind, fact, facts.get(fact), facts["base"]), cfg.versions)
        base = bisect_right(froms, hidden[anchors[i]]) - 1
        free, placed = list(range(1, cfg.versions)), {}
        for spec in specs[i]:
            j = base if base in free and rng.random() < 0.6 else rng.choice(free)
            free.remove(j)
            placed[j] = spec
        versions = []
        for j in range(cfg.versions):
            c = placed.get(j)
            if c:
                c = ({"id": f"X{next(clause_ids)}", "type": "transitional", "events": [ids[e] for e in c["events"]],
                      **{k: c[k] for k in ("op", "min") if k in c and c.get("op") != "all"}}
                     if c["type"] == "transitional" else
                     {"id": f"X{next(clause_ids)}", "type": "exemption", "rule": f"R{c['rule'] + 1}"})
            versions.append({"id": f"R{i + 1}.v{j + 1}", "promulgated": iso(proms[j]), "effective_from": iso(froms[j]),
                             "value": values[j], "clause": c})
        rules.append({"id": f"R{i + 1}", "kind": kind, "fact": fact, "anchor": ids[anchors[i]],
                      "lenity": {"id": f"X{next(clause_ids)}", "event": ids["adjudicated"]} if lenity == i else None,
                      "versions": versions})
    missing = set(rng.sample(types, int(cfg.missing * cfg.events + 0.5)))
    events = [{"id": ids[t], "type": t, "date": None if t in missing else iso(hidden[t]), "recorded": iso(recorded[t])}
              for t in types]
    data = {"facts": facts, "events": events, "rules": rules, "corrections": []}
    last = max([day(e["recorded"]) for e in events] + [day(v["promulgated"]) for r in rules for v in r["versions"]])
    add_corrections(data, cfg.corrections, rng, last, hidden, ids, needed)
    known_at = None
    if cfg.as_known:
        known_at = iso(rng.randint(max(recorded[t] for t in needed), last + 30))
    cut = day(known_at)
    data["question"] = {"known_at": known_at, "rules": [r["id"] for r in rules],
                        "decisions": ["D1"] + ["D2"] * ("penalty" in kinds),
                        "corrections": [c["id"] for c in data["corrections"] if cut is None or day(c["recorded"]) <= cut]}
    return data


def bounds(data, event_id, hidden_day):
    """Open interval an event may move within: between its process neighbours, after every rule's first version."""
    order = {e["id"]: TYPES.index(e["type"]) for e in data["events"]}
    mine = order[event_id]
    floor = max(day(r["versions"][0]["effective_from"]) for r in data["rules"])
    dated = {e["id"]: day(e["date"]) for e in data["events"] if e["date"] is not None}
    if mine >= len(CORE):
        return max(floor, hidden_day - 120), hidden_day + 120
    before = [d for e, d in dated.items() if e != event_id and order[e] < mine and order[e] < len(CORE)]
    after = [d for e, d in dated.items() if e != event_id and mine < order[e] < len(CORE)]
    return max([floor, hidden_day - 120] + before), min([hidden_day + 120] + after)


def add_corrections(data, count, rng, last, hidden, ids, needed):
    used, t, by_type = set(), last, {e["id"]: e for e in data["events"]}
    shifted_rules = set()
    for n in range(1, count + 1):
        t += rng.randint(5, 60)
        for _ in range(100):
            field = rng.choice(("date", "effective_from", "value"))
            if field == "date":
                typ = rng.choice(sorted(needed))
                target = ids[typ]
                if target in used:
                    continue
                if by_type[target]["date"] is None:
                    value = hidden[typ]  # the correction supplies the missing date
                else:
                    lo, hi = bounds(data, target, hidden[typ])
                    value = hidden[typ] + rng.choice((-1, 1)) * rng.randint(3, 60)
                    if not lo < value < min(hi, t) or value == hidden[typ]:
                        continue
                value = iso(value)
            else:
                r = rng.choice(data["rules"])
                j = rng.randrange(1 if field == "effective_from" else 0, len(r["versions"]))
                target = r["versions"][j]["id"]
                if target in used or (field == "effective_from" and (j == 0 or r["id"] in shifted_rules)):
                    continue
                if field == "effective_from":
                    froms = [day(v["effective_from"]) for v in r["versions"]]
                    nxt = froms[j + 1] if j + 1 < len(froms) else froms[j] + 120
                    if nxt - froms[j - 1] < 3:
                        continue
                    value = rng.randint(froms[j - 1] + 1, nxt - 1)
                    if value == froms[j]:
                        continue
                    value = iso(value)
                    shifted_rules.add(r["id"])
                else:
                    fact = r["fact"]
                    pool = value_pool(r["kind"], fact, data["facts"].get(fact), data["facts"]["base"])
                    value = rng.choice([v for v in pool if v != r["versions"][j]["value"]])
            used.add(target)
            data["corrections"].append({"id": f"C{n}", "recorded": iso(t), "target": target, "field": field,
                                        "value": value})
            break
        else:
            raise Infeasible


# --- measurement, level checks, cases ------------------------------------------------------------

def inputs(r):
    """Distinct inputs a rule's own version selection reads."""
    found = {r["anchor"]}
    for v in r["versions"]:
        c = v["clause"]
        if c:
            found |= set(c["events"]) if c["type"] == "transitional" else {"rule:" + c["rule"]}
    if r["lenity"]:
        found.add(r["lenity"]["event"])
    return found


def measure(data):
    rules = data["rules"]
    deps = {r["id"]: [v["clause"]["rule"] for v in r["versions"] if v["clause"] and v["clause"]["type"] == "exemption"]
            for r in rules}
    depth = lambda rid: max((1 + depth(p) for p in deps[rid]), default=0)  # noqa: E731
    kind_of = {e["id"]: e["type"] for e in data["events"]}
    return {"events": len(data["events"]), "rules": len(rules), "versions": max(len(r["versions"]) for r in rules),
            "depth": max(depth(r["id"]) for r in rules), "order": max(len(inputs(r)) for r in rules),
            "exceptions": sum(v["clause"] is not None for r in rules for v in r["versions"])
            + sum(r["lenity"] is not None for r in rules),
            "corrections": len(data["corrections"]), "missing": sum(e["date"] is None for e in data["events"]),
            "kinds": "+".join(sorted(r["kind"] for r in rules)), "penalty": any(r["kind"] == "penalty" for r in rules),
            "lenity": any(r["lenity"] for r in rules), "as_known": data["question"]["known_at"] is not None,
            "pairings": sorted({f"{r['kind']}:{kind_of[r['anchor']]}" for r in rules})}


def compound_clause(data, k):
    """(rule, version) of the compound clause: on the first rule with k inputs, the transitional
    clause listing the most events; None if that rule has none or several list that many."""
    for r in data["rules"]:
        if len(inputs(r)) == k:
            listed = [v for v in r["versions"] if v["clause"] and v["clause"]["type"] == "transitional"]
            most = [v for v in listed if len(v["clause"]["events"]) == max(len(u["clause"]["events"]) for u in listed)]
            return (r, most[0]) if len(most) == 1 else None
    return None


def redated(data, event_id, when):
    """A copy with event `event_id` dated `when` (a day number) in every record of its date."""
    out = copy.deepcopy(data)
    for e in out["events"]:
        if e["id"] == event_id:
            e["date"] = iso(when)
    for c in out["corrections"]:
        if c["field"] == "date" and c["target"] == event_id:
            c["value"] = iso(when)
    return out


def other_roles(data, rule, clause):
    """Events that can affect `rule` other than through `clause`: its anchor, lenity event and other
    transitional clauses, and everything a rule its exemptions reference reads (transitively)."""
    rules = {r["id"]: r for r in data["rules"]}
    found, todo, seen = set(), [rule["id"]], set()
    while todo:
        r = rules[todo.pop()]
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        found.add(r["anchor"])
        if r["lenity"]:
            found.add(r["lenity"]["event"])
        for v in r["versions"]:
            c = v["clause"]
            if c and c["type"] == "exemption":
                todo.append(c["rule"])
            elif c and c is not clause:
                found.update(c["events"])
    return found


def compound_detail(data, k):
    """The compound clause on dates as known at the question: {"status", "op", "min", "predicates"},
    or None if there is no unique, evaluated, single-role compound clause with every date known.

    predicates[i]: listed event i is dated before the version start. A predicate is pivotal if
    flipping it alone changes whether the clause holds. status: "fires" (the clause holds) or
    "near_miss" (it does not, and one flip makes it hold), each only if some predicate is pivotal
    and moving each listed event across the start changes the rule's version exactly when its
    predicate is pivotal; otherwise None (no pivotal predicate, or masked, e.g. by lenity). For
    "all" this is: fires = every event before the start, near_miss = exactly one is not.
    """
    known_at = data["question"]["known_at"]
    res = resolve(data, known_at)
    found = compound_clause(data, k)
    if found is None or found[1]["clause"]["id"] not in res["evaluated"]:
        return None
    (rule, version), clause = found, found[1]["clause"]
    events = clause["events"]
    if set(events) & other_roles(data, rule, clause):
        return None
    dates, versions, _ = snapshot(data, known_at)
    start, when = versions.get(version["id"], {}).get("from"), [dates[e] for e in events]
    if start is None or None in when:
        return None
    pred = [d < start for d in when]
    op, need, true = clause.get("op", "all"), clause.get("min"), sum(pred)
    holds = satisfied(op, need, len(pred), true)
    pivot = [satisfied(op, need, len(pred), true - 1 if p else true + 1) != holds for p in pred]
    status = ("fires" if holds else "near_miss") if any(pivot) else None
    for e, d, expect in zip(events if status else (), when, pivot):
        try:
            moved = resolve(redated(data, e, start if d < start else start - 1), known_at)["versions"][rule["id"]]
        except ValueError:  # the moved event anchors a rule with no version in force then
            status = None
            break
        if (moved != res["versions"][rule["id"]]) != expect:
            status = None
            break
    return {"status": status, "op": op, "min": need, "predicates": [int(x) for x in pred]}


def compound_status(data, k):
    """Status of the compound clause ("fires" / "near_miss" / None); see compound_detail."""
    detail = compound_detail(data, k) if k >= 2 else None
    return detail and detail["status"]


def compound_factors(data, order, v2):
    """factors["compound"], and in release v2 also the operator, threshold and predicate values."""
    detail = compound_detail(data, order) if order >= 2 else None
    defined = detail if detail and detail["status"] else None  # predicates are recorded only with a status
    out = {"compound": defined and defined["status"]}
    if v2:
        out.update(compound_op=defined and defined["op"], compound_min=defined and defined["min"],
                   predicates=defined and defined["predicates"])
    return out


def heldout_tags(factors):
    tags = ["order"] * (factors["order"] > 2) + ["depth"] * (factors["depth"] > 2)
    pairs = {f"{k}:{t}" for k, t in HELDOUT_PAIRS}
    return tags + ["pairing"] * bool(pairs & set(factors["pairings"]))


def exercised(level, data, gold, target):
    """Is the level's feature present, and does it change the answer exactly when `target`?"""
    res = resolve(data, data["question"]["known_at"])
    clause_type = {v["clause"]["id"]: v["clause"]["type"] for r in data["rules"] for v in r["versions"] if v["clause"]}
    if level == "L1":
        newest = data["rules"][0]["versions"][-1]["id"]
        return (gold["versions"]["R1"] != newest) == target
    if level == "L2":
        return gold["versions"]["R1"] != "insufficient" and (
            outputs(resolve(data, None)) != outputs(res)) == target
    if level == "L3":
        return len({r["anchor"] for r in data["rules"]}) > 1 and (
            resolve(data, None, anchor="latest")["versions"] != gold["versions"]) == target
    if level == "L4":
        return bool(res["evaluated"]) and bool(gold["fired"]) == target
    if level == "L5":
        exempt = {c for c in res["evaluated"] if clause_type.get(c) == "exemption"}
        return bool(exempt) and bool(exempt & set(gold["fired"])) == target
    if level == "L6":
        return any(d.startswith("D") for changed in gold["propagation"].values() for d in changed)
    return True


def finish(case, book="seen"):
    """Gold, independent check, factors and text views; raises on any disagreement."""
    case["gold"] = derive(case["input"])
    check(case)
    case["nl"] = {"book": book, **readback(case["input"], book)}
    return case


def make_case(case_id, split, level, seed_key, *, config=None, heldout=None, target=True, compound=None,
              draw=preset, book="seen", family=None):
    """`compound`: required status of the order-k clause ("fires" / "near_miss"), "any" (either), or
    None (not controlled). `draw(level, rng, heldout)` gives each attempt's configuration when
    `config` is None; `book` is the phrasebook of the text views; `family` overrides the family id
    (release v2 keeps family ids distinct from v1's)."""
    for attempt in range(ATTEMPTS):
        rng = Random(f"{seed_key}/{attempt}")
        cfg = config or draw(level, rng, heldout)
        try:
            data = build(cfg, rng)
        except Infeasible:
            continue
        gold = derive(data)
        if config is None and not exercised(level, data, gold, target):
            continue
        factors = measure(data)
        v2 = cfg.version >= 2
        found = compound_factors(data, factors["order"], v2)
        status = found["compound"]
        if compound is not None and (status is None or compound not in ("any", status)):
            continue
        factors["compound"] = status
        factors["missing_rate"] = cfg.missing
        if v2:
            read = {r["anchor"] for r in data["rules"]} | {r["lenity"]["event"] for r in data["rules"] if r["lenity"]}
            read |= {e for r in data["rules"] for v in r["versions"] if v["clause"] and v["clause"]["type"] == "transitional"
                     for e in v["clause"]["events"]}
            factors.update({k: v for k, v in found.items() if k != "compound"},
                           distractors=len(data["events"]) - len(read), epoch=cfg.epoch,
                           ops=sorted({v["clause"].get("op", "all") for r in data["rules"] for v in r["versions"]
                                       if v["clause"] and v["clause"]["type"] == "transitional"}))
        if config is not None:
            wanted = {"events": cfg.events, "rules": cfg.rules, "versions": cfg.versions, "depth": cfg.depth,
                      "order": cfg.order, "exceptions": cfg.exceptions, "corrections": cfg.corrections,
                      "missing": int(cfg.missing * cfg.events + 0.5)}
            if cfg.distractors >= 0:
                wanted.pop("events")
                wanted["distractors"] = cfg.distractors
            if any(factors[k] != v for k, v in wanted.items()):
                raise AssertionError(f"{case_id}: measured {factors} differs from {wanted}")
        case = {"case_id": case_id, "family_id": family or case_id, "split": split, "level": level,
                "variant": "original", "contrast": None, "edit": None, "factors": factors,
                "heldout": heldout_tags(factors), "input": data}
        return finish(case, book)
    raise RuntimeError(f"{case_id}: no draw met the configuration in {ATTEMPTS} attempts")


def counterfactual(case, rng, want_change):
    """A twin with one event date moved; `edit` flags the outputs that must change and must stay."""
    data, gold = case["input"], case["gold"]
    corrected = {c["target"] for c in data["corrections"]}
    reads = {r["anchor"] for r in data["rules"]} | {e for r in data["rules"] for v in r["versions"]
                                                    if v["clause"] and v["clause"]["type"] == "transitional"
                                                    for e in v["clause"]["events"]}
    reads |= {r["lenity"]["event"] for r in data["rules"] if r["lenity"]}
    events = [e for e in data["events"] if e["date"] is not None and e["id"] not in corrected]
    rng.shuffle(events)
    events.sort(key=lambda e: e["id"] not in reads)
    cut = day(data["question"]["known_at"])
    first_fix = min((day(c["recorded"]) for c in data["corrections"]), default=None)
    before = outputs(resolve(data, data["question"]["known_at"]))
    fallback = None
    for e in events:
        old, written = day(e["date"]), day(e["recorded"])
        lo, hi = bounds(data, e["id"], old)
        if hi - lo < 2:
            continue
        for new in rng.sample(range(lo + 1, hi), min(15, hi - lo - 1)):
            if new == old:
                continue
            new_written = written if new <= written else new + (written - old)
            if first_fix is not None and new_written >= first_fix:
                continue
            if cut is not None and (new_written <= cut) != (written <= cut):
                continue
            twin = copy.deepcopy(data)
            moved = next(x for x in twin["events"] if x["id"] == e["id"])
            moved["date"], moved["recorded"] = iso(new), iso(new_written)
            after = outputs(resolve(twin, data["question"]["known_at"]))
            changed = sorted((k for k in before if before[k] != after[k]), key=key)
            found = (twin, e["id"], iso(old), iso(new), changed)
            if bool(changed) == want_change:
                return _twin(case, *found)
            fallback = fallback or found
    if fallback is None:
        return None
    return _twin(case, *fallback)


def _twin(case, data, event_id, old, new, changed):
    outs = list(case["gold"]["versions"]) + list(case["gold"]["decisions"])
    order = case["factors"]["order"]  # a moved date leaves structure alone but can change the compound status
    factors = {**case["factors"], **compound_factors(data, order, "predicates" in case["factors"])}
    twin = {**{k: case[k] for k in ("family_id", "split", "level", "heldout")}, "factors": factors,
            "case_id": case["case_id"] + "~cf", "variant": "counterfactual", "contrast": case["case_id"],
            "edit": {"event": event_id, "from": old, "to": new, "must_change": changed,
                     "must_stay": [o for o in outs if o not in changed]},
            "input": data}
    case["contrast"] = twin["case_id"]
    return finish(twin, case["nl"]["book"])


def generate_split(split, n, seed=911, twins=True):
    """`n` original cases (levels balanced) and, with `twins`, one counterfactual twin each.

    test_heldout alternates interaction order k=3-4 (levels L4-L6) and held-out kind:anchor pairs
    (all levels); train, dev and test_iid keep k <= 2, depth <= 2 and seen pairs only.
    """
    for i in range(n):
        heldout = None
        if split == "test_heldout":
            heldout = ("order", "pairing")[i % 2]
            level = ("L4", "L5", "L6")[(i // 2) % 3] if heldout == "order" else LEVELS[(i // 2) % 6]
            target = (i // 12) % 2 == 0
        else:
            level, target = LEVELS[i % 6], (i // 6) % 2 == 0
        compound = None
        if heldout == "order":
            # L4's target already splits it (a fired clause or none); L5-L6 alternate within each target block.
            compound = "any" if level == "L4" else ("fires", "near_miss")[(i // 6) % 2]
        case = make_case(f"jtd-{split}-{i:05d}", split, level, f"jtd/{seed}/{split}/{i}", heldout=heldout, target=target,
                         compound=compound)
        twin = counterfactual(case, Random(f"jtd/{seed}/{split}/{i}/cf"), want_change=i % 4 < 2) if twins else None
        yield case
        if twin is not None:
            yield twin


def generate_sweep(factor, n, seed=911):
    """`n` cases per value of `factor`; every other factor stays at the sweep's base configuration."""
    base, values = SWEEPS[factor]
    for value in values:
        cfg = replace(base, **{factor: value})
        for i in range(n):
            cid = f"jtd-sweep-{factor}-{value}-{i:04d}"
            control = ("fires", "near_miss")[i % 2] if factor == "order" else None
            yield make_case(cid, f"sweep-{factor}", "sweep", f"jtd/{seed}/sweep/{factor}/{value}/{i}", config=cfg,
                            compound=control)


def unseen(case):
    """The same case with its text in the unseen phrasebook."""
    out = copy.deepcopy(case)
    out["nl"] = {"book": "unseen", **readback(case["input"], "unseen")}
    return out


def config_dict(cfg):
    """The configuration as a dict; release v2 fields only when they differ from the v1 defaults."""
    return {k: v for k, v in asdict(cfg).items() if k not in V2_FIELDS or v != getattr(BASE, k)}

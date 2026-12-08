"""Independent re-derivation of SOOK-JTD gold. Generation stops if it disagrees with the resolver.

Same semantics as resolver.py, deliberately different method:
- state: every field (event date, version start, version value) is a list of timestamped
  assertions and the latest one recorded by the cutoff wins; there is no ordered replay;
- versions: a day-by-day table over the case's date range built from explicit intervals
  [start, next start), the next start found by pairwise comparison; every day must have at most
  one version, and every looked-up day exactly one;
- transitional clauses compare table positions (the version in force on the event's day comes
  before the clause's version) instead of comparing dates, and settle unknown predicates by the
  two extreme fillings (operators are monotone in the count of true predicates) instead of
  enumerating them;
- clause chains: the applied version is the unique candidate whose own clause does not hold
  while every clause from the base version down to just above it holds (no loop);
- dependencies between rules: repeated passes until every rule is resolved (no recursion);
- decisions, evidence, intervals and propagation: separate code.
"""
from collections import defaultdict
from datetime import date

INSUFFICIENT = "insufficient"
WAIT = object()


class Disagreement(ValueError):
    pass


def _n(text):
    return date.fromisoformat(text).toordinal()


def _text(n):
    return date.fromordinal(n).isoformat()


def _sort(ids):
    def natural(i):
        head, _, tail = i.partition(".")
        return head[0], int(head[1:]), len(tail), tail
    return sorted(ids, key=natural)


def _state(data, cut):
    def latest(claims):
        claims = [c for c in claims if cut is None or c[0] <= cut]
        return max(claims, key=lambda c: c[0])[1] if claims else None

    when, start, value, exists = defaultdict(list), defaultdict(list), defaultdict(list), set()
    for e in data["events"]:
        when[e["id"]].append((_n(e["recorded"]), None if e["date"] is None else _n(e["date"])))
    for r in data["rules"]:
        for v in r["versions"]:
            written = _n(v["promulgated"])
            if cut is None or written <= cut:
                exists.add(v["id"])
            start[v["id"]].append((written, _n(v["effective_from"])))
            value[v["id"]].append((written, v["value"]))
    applied = set()
    for c in data["corrections"]:
        claim = _n(c["recorded"])
        if cut is None or claim <= cut:
            applied.add(c["id"])
        if c["field"] == "date":
            when[c["target"]].append((claim, _n(c["value"])))
        elif c["field"] == "effective_from":
            start[c["target"]].append((claim, _n(c["value"])))
        else:
            value[c["target"]].append((claim, c["value"]))
    dates = {e: latest(claims) for e, claims in when.items()}
    return dates, {v: latest(start[v]) for v in exists}, {v: latest(value[v]) for v in exists}, applied


def _evaluate(data, cut):
    dates, starts, values, applied = _state(data, cut)
    rules = {r["id"]: r for r in data["rules"]}
    clause = {v["id"]: v["clause"] for r in data["rules"] for v in r["versions"]}
    known = [d for d in dates.values() if d is not None]
    lo, hi = min(known or starts.values()), max(known + list(starts.values()))
    table, rank, ends = {}, {}, {}
    for rid, r in rules.items():
        mine = [v["id"] for v in r["versions"] if v["id"] in starts]
        for u in mine:
            later = [starts[w] for w in mine if starts[w] > starts[u]]
            ends[u] = min(later) if later else None
            rank[u] = sum(starts[w] < starts[u] for w in mine)
        days = {}
        for d in range(lo, hi + 1):
            here = [u for u in mine if starts[u] <= d and (ends[u] is None or d < ends[u])]
            if len(here) > 1:
                raise Disagreement(f"{rid}: two versions in force on {_text(d)}")
            days[d] = here[0] if here else None
        table[rid] = days

    def in_force(rid, d):
        if table[rid].get(d) is None:
            raise Disagreement(f"{rid}: no version in force on {_text(d)}")
        return table[rid][d]

    outcome, chosen, fired, read = {}, {}, set(), set()

    def attempt(rid):
        r = rules[rid]
        read.add(r["anchor"])
        if dates[r["anchor"]] is None:
            return INSUFFICIENT
        base = in_force(rid, dates[r["anchor"]])
        below = [u for u in starts if u.startswith(rid + ".") and rank[u] <= rank[base]]
        truth = {}
        for u in below:
            c = clause[u]
            if c is None:
                truth[u] = "free"
            elif c["type"] == "exemption":
                if c["rule"] not in outcome:
                    return WAIT
                truth[u] = None if outcome[c["rule"]] == INSUFFICIENT else outcome[c["rule"]]
            else:
                facts = [None if dates[e] is None else rank[in_force(rid, dates[e])] < rank[u] for e in c["events"]]
                truth[u] = _clause(c, facts)
        final = [f for f in below if truth[f] in (False, "free")
                 and all(truth[u] is True for u in below if rank[u] > rank[f])]
        if len(final) > 1:
            raise Disagreement(f"{rid}: several versions satisfy the clause chain")
        stop = final[0] if final else max((u for u in below if truth[u] is not True), key=rank.get)
        for u in below:
            if rank[u] >= rank[stop] and clause[u] is not None and clause[u]["type"] == "transitional":
                read.update(clause[u]["events"])
        if not final:
            return INSUFFICIENT
        moved = [clause[u]["id"] for u in below if rank[u] > rank[stop]]
        pick = final[0]
        if r["lenity"]:
            read.add(r["lenity"]["event"])
            ref = dates[r["lenity"]["event"]]
            if ref is None:
                return INSUFFICIENT
            later = in_force(rid, ref)
            if values[later] < values[pick]:
                moved.append(r["lenity"]["id"])
                pick = later
        fired.update(moved)
        return pick

    pending = set(rules)
    while pending:
        done = []
        for rid in sorted(pending):
            result = attempt(rid)
            if result is WAIT:
                continue
            chosen[rid] = result
            r = rules[rid]
            outcome[rid] = (INSUFFICIENT if result == INSUFFICIENT
                            else data["facts"][r["fact"]] >= values[result] if r["kind"] == "gate" else values[result])
            done.append(rid)
        if not done:
            raise Disagreement("rule dependencies form a cycle")
        pending.difference_update(done)

    decisions = _decisions(data, rules, outcome)
    cited = set(read) | fired | {c["id"] for c in data["corrections"] if c["id"] in applied
                                  and (c["field"] != "date" or c["target"] in read)}
    intervals = {u: [_text(starts[u]), None if ends[u] is None else _text(ends[u])] for u in starts}
    anchors = {rid: INSUFFICIENT if dates[r["anchor"]] is None else _text(dates[r["anchor"]]) for rid, r in rules.items()}
    return {"anchors": anchors, "versions": chosen, "outcomes": outcome, "decisions": decisions,
            "fired": _sort(fired), "evidence": _sort(cited), "intervals": intervals, "applied": applied}


def _clause(c, facts):
    """Truth of a transitional clause from its predicates (None = unknown). Every operator is monotone
    in the number of true predicates, so the answer is determined iff it is the same with all unknown
    predicates false and with all of them true."""
    op, n = c.get("op", "all"), len(facts)
    low = sum(f is True for f in facts)
    high = low + sum(f is None for f in facts)
    test = {"all": lambda t: t == n, "any": lambda t: t > 0, "none": lambda t: t == 0,
            "at_least": lambda t: t >= c["min"]}[op]
    return test(low) if test(low) == test(high) else None


def _decisions(data, rules, outcome):
    by_kind = defaultdict(list)
    for rid in _sort(rules):
        by_kind[rules[rid]["kind"]].append(outcome[rid])
    if False in [v for v in by_kind["gate"] if isinstance(v, bool)]:
        grant = ("reject", 0)
    elif INSUFFICIENT in by_kind["gate"] + by_kind["rate"] + by_kind["cap"]:
        grant = (INSUFFICIENT, None)
    else:
        total = data["facts"]["base"] * (by_kind["rate"][0] if by_kind["rate"] else 100) // 100
        ceiling = by_kind["cap"][0] if by_kind["cap"] else total
        grant = ("grant_capped", ceiling) if total > ceiling else ("grant", total)
    result = {"D1": {"label": grant[0], "amount": grant[1]}}
    if by_kind["penalty"]:
        share = by_kind["penalty"][0]
        table = {"reject": ("none", 0), INSUFFICIENT: (INSUFFICIENT, None)}
        if grant[0] in table:
            sanction = table[grant[0]]
        elif share == INSUFFICIENT:
            sanction = (INSUFFICIENT, None)
        else:
            sanction = ("revoke", grant[1]) if share >= 100 else ("clawback", grant[1] * share // 100)
        result["D2"] = {"label": sanction[0], "amount": sanction[1]}
    return result


def recompute(data):
    """Labels for a case input, computed by this module alone."""
    known_at = data["question"]["known_at"]
    cut = None if known_at is None else _n(known_at)
    main = _evaluate(data, cut)
    spread = {}
    for c in data["corrections"]:
        t = _n(c["recorded"])
        if cut is not None and t > cut:
            continue
        before, after = _evaluate(data, t - 1), _evaluate(data, t)
        changed = [rid for rid in before["versions"] if before["versions"][rid] != after["versions"][rid]]
        changed += [d for d in before["decisions"] if before["decisions"][d] != after["decisions"][d]]
        spread[c["id"]] = _sort(changed)
    main["propagation"] = spread
    return main


def check(case):
    """Raise Disagreement unless every gold label equals the independent derivation."""
    gold, mine = case["gold"], recompute(case["input"])
    for field in ("anchors", "versions", "outcomes", "decisions", "fired", "evidence", "intervals", "propagation"):
        if gold[field] != mine[field]:
            raise Disagreement(f"{case['case_id']}: {field} differs: resolver {gold[field]} vs checker {mine[field]}")
    if gold["acceptable_versions"] != [gold["versions"]]:
        raise Disagreement(f"{case['case_id']}: the semantics admits exactly one version vector")

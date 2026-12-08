"""Symbolic resolver: the gold derivation of a SOOK-JTD case (`case["input"]`).

Semantics (checker.py re-derives every label from the same rules by a different method):

- Dates are calendar days. As known at T, an event has a date once its record (or a correction of
  it) is recorded on or before T; a rule version exists once promulgated on or before T; a
  correction recorded on or before T overwrites the field it targets. T None uses every record.
- Among the versions that exist, the one in force on a day is the one with the latest effective
  date on or before that day, so a version ends where the next one starts.
- A rule's base version is the one in force on the date of the rule's anchor event.
- A clause on a version sends the case to the previous version, whose own clause is checked next:
  `transitional` if the listed events dated before this version's effective date satisfy its
  operator (`op`, default "all"; release v2 adds "any", "at_least" with `min`, and "none"),
  `exemption` if the requirement (threshold) of the referenced rule is met.
- `lenity` (penalty rules): afterwards, the version in force on the reference event's date
  applies if its rate is lower.
- A comparison with an unknown date is unknown and unknowns propagate by three-valued (Kleene)
  logic: "all events precede" is false once one known date does not precede, a failed threshold
  rejects whatever else is unknown. An output that still depends on an unknown is
  "insufficient". Dates are never inferred from the order of events.

The keyword options of `resolve` ablate parts of the rule; they exist only for the diagnostic
baselines (baselines/jtd_baselines.py) and are never used to make gold.
"""
from bisect import bisect_right
from datetime import date

INSUFFICIENT = "insufficient"
OPS = ("all", "any", "at_least", "none")


def satisfied(op, need, listed, true):
    """Does a transitional clause hold when `true` of its `listed` predicates are true?"""
    return {"all": true == listed, "any": true >= 1, "at_least": true >= (need or 0), "none": true == 0}[op]


def clause_truth(clause, known):
    """Kleene truth of a transitional clause over its predicates (True / False / None for unknown):
    determined only if every way of filling in the unknown predicates gives the same answer."""
    op, true, unknown = clause.get("op", "all"), known.count(True), known.count(None)
    possible = {satisfied(op, clause.get("min"), len(known), t) for t in range(true, true + unknown + 1)}
    return possible.pop() if len(possible) == 1 else None


def day(text):
    return None if text is None else date.fromisoformat(text).toordinal()


def iso(number):
    return None if number is None else date.fromordinal(number).isoformat()


def key(identifier):
    """Natural order of ids: E2 < E10, R1 < R1.v2 < R1.v10."""
    head, _, tail = identifier.partition(".")
    return head[0], int(head[1:]), len(tail), tail


def snapshot(data, known_at=None, *, corrections=True, exclude=()):
    """(event dates, existing versions {id: {"from", "value"}}, applied corrections) as known at `known_at`."""
    cut = day(known_at)
    known = lambda text: cut is None or day(text) <= cut  # noqa: E731
    dates = {e["id"]: day(e["date"]) if known(e["recorded"]) else None for e in data["events"]}
    versions = {v["id"]: {"from": day(v["effective_from"]), "value": v["value"]}
                for r in data["rules"] for v in r["versions"] if known(v["promulgated"])}
    fixes = sorted((c for c in data["corrections"] if corrections and c["id"] not in exclude and known(c["recorded"])),
                   key=lambda c: c["recorded"])
    for c in fixes:
        if c["field"] == "date":
            dates[c["target"]] = day(c["value"])
        elif c["target"] in versions:
            if c["field"] == "effective_from":
                versions[c["target"]]["from"] = day(c["value"])
            else:
                versions[c["target"]]["value"] = c["value"]
    return dates, versions, fixes


def decide(data, outcomes):
    """Decisions from rule outcomes (threshold met: bool; rate, cap, clawback rate: int).

    D1 grant: reject (0) if a threshold is not met; else requested amount x rate / 100, cut to the
    cap (grant_capped) or not (grant). D2 sanction, only with a clawback rule: none (0) after a
    rejection; revoke (the whole grant) at a rate of 100 or more; else clawback of grant x rate / 100.
    Amounts are integers in units of 10,000 KRW, rounded down.
    """
    kinds = sorted(((r["id"], r["kind"]) for r in data["rules"]), key=lambda x: key(x[0]))
    pick = lambda kind: [outcomes[rid] for rid, k in kinds if k == kind]  # noqa: E731
    gates, rate, cap = pick("gate"), (pick("rate") or [100])[0], (pick("cap") or [None])[0]
    if any(g is False for g in gates):
        grant = {"label": "reject", "amount": 0}
    elif INSUFFICIENT in gates or INSUFFICIENT in (rate, cap):
        grant = {"label": INSUFFICIENT, "amount": None}
    else:
        amount = data["facts"]["base"] * rate // 100
        grant = ({"label": "grant_capped", "amount": cap} if cap is not None and amount > cap
                 else {"label": "grant", "amount": amount})
    decisions = {"D1": grant}
    if any(k == "penalty" for _, k in kinds):
        share = pick("penalty")[0]
        if grant["label"] == "reject":
            decisions["D2"] = {"label": "none", "amount": 0}
        elif INSUFFICIENT in (grant["label"], share):
            decisions["D2"] = {"label": INSUFFICIENT, "amount": None}
        elif share >= 100:
            decisions["D2"] = {"label": "revoke", "amount": grant["amount"]}
        else:
            decisions["D2"] = {"label": "clawback", "amount": grant["amount"] * share // 100}
    return decisions


def resolve(data, known_at=None, *, anchor="policy", clauses=True, latest=False, corrections=True,
            exclude=(), override=None, partial=False):
    """Evaluate every rule and decision as known at `known_at`.

    Ablations (baselines only): `anchor="latest"` dates every rule by the latest known event;
    `clauses=False` ignores transitional, exemption and lenity clauses; `latest=True` takes each
    rule's newest existing version; `corrections=False` ignores correction records; `partial=True`
    checks only the first event a transitional clause lists (a reader that does not combine all k - 1
    conditions of an order-k clause). `exclude`
    drops corrections by id; `override` fixes the outcome of some rules (constraint tables).
    """
    dates, values, fixes = snapshot(data, known_at, corrections=corrections, exclude=exclude)
    rules = {r["id"]: r for r in data["rules"]}
    clause = {v["id"]: v["clause"] for r in data["rules"] for v in r["versions"]}
    seq = {rid: sorted((values[v["id"]]["from"], v["id"]) for v in r["versions"] if v["id"] in values)
           for rid, r in rules.items()}
    last = max((d for d in dates.values() if d is not None), default=None)
    read, fired, evaluated, base, chain, memo = set(), set(), set(), {}, {}, {}

    def at(rid, when):
        i = bisect_right([start for start, _ in seq[rid]], when) - 1
        if i < 0:
            raise ValueError(f"{rid}: no version in force on {iso(when)}")
        return i

    def outcome(rid):
        if override and rid in override:
            return override[rid]
        chosen = version(rid)
        if chosen == INSUFFICIENT:
            return chosen
        value = values[chosen]["value"]
        return data["facts"][rules[rid]["fact"]] >= value if rules[rid]["kind"] == "gate" else value

    def holds(c, start):
        evaluated.add(c["id"])
        if c["type"] == "exemption":
            met = outcome(c["rule"])
            return None if met == INSUFFICIENT else met
        listed = c["events"][:1] if partial else c["events"]
        read.update(listed)
        known = [None if dates[e] is None else dates[e] < start for e in listed]
        return clause_truth(c, known)

    def version(rid):
        if rid not in memo:
            memo[rid] = select(rid)
        return memo[rid]

    def select(rid):
        r, s = rules[rid], seq[rid]
        if latest:
            i = len(s) - 1
        else:
            if anchor == "latest":
                when = last
            else:
                read.add(r["anchor"])
                when = dates[r["anchor"]]
            if when is None:
                return INSUFFICIENT
            i = at(rid, when)
        base[rid] = s[i][1]
        hits = []
        while clauses and (c := clause[s[i][1]]) is not None:
            truth = holds(c, s[i][0])
            if truth is None:
                return INSUFFICIENT
            if not truth:
                break
            if i == 0:
                raise ValueError(f"{rid}: a clause on the first version")
            hits.append(c["id"])
            i -= 1
        chosen = chain[rid] = s[i][1]
        if clauses and r["lenity"]:
            evaluated.add(r["lenity"]["id"])
            read.add(r["lenity"]["event"])
            ref = dates[r["lenity"]["event"]]
            if ref is None:
                return INSUFFICIENT
            other = s[at(rid, ref)][1]
            if values[other]["value"] < values[chosen]["value"]:
                hits.append(r["lenity"]["id"])
                chosen = other
        fired.update(hits)  # only a determined version reports the clauses that moved it
        return chosen

    order = sorted(rules, key=key)
    versions = {rid: version(rid) for rid in order}
    outcomes = {rid: outcome(rid) for rid in order}
    anchors = {rid: (iso(last) if anchor == "latest" else iso(dates[rules[rid]["anchor"]])) or INSUFFICIENT
               for rid in order}
    cited = read | fired | {c["id"] for c in fixes if c["field"] != "date" or c["target"] in read}
    return {"anchors": anchors, "versions": versions, "outcomes": outcomes, "decisions": decide(data, outcomes),
            "fired": sorted(fired, key=key), "evidence": sorted(cited, key=key), "evaluated": evaluated,
            "base": base, "chain": chain, "seq": seq, "dates": dates, "values": values}


def outputs(result):
    """Rule versions and decisions: the outputs a correction can change."""
    return {**result["versions"], **{d: (v["label"], v["amount"]) for d, v in result["decisions"].items()}}


def propagation(data, known_at=None, *, cutoff=True, **options):
    """For each correction recorded by `known_at`: the outputs that change on its record day
    (known the day before vs known that day). `cutoff=False` (a method without record time)
    compares every record without the correction against every record."""
    cut = day(known_at)
    result = {}
    for c in sorted(data["corrections"], key=lambda c: key(c["id"])):
        t = day(c["recorded"])
        if cut is not None and t > cut:
            continue
        if cutoff:
            before, after = resolve(data, iso(t - 1), **options), resolve(data, iso(t), **options)
        else:
            before, after = resolve(data, None, exclude={c["id"]}, **options), resolve(data, None, **options)
        a, b = outputs(before), outputs(after)
        result[c["id"]] = sorted((k for k in a if a[k] != b[k]), key=key)
    return result


def constraints(data, res, known_at):
    """Hard constraints a correct answer satisfies, each stored with what it allows.

    cutoff: the version exists as known at the cutoff; order: the version took effect on or before
    the latest date the rule reads (no retroactive application); interval: with no clause applied,
    the version in force on the anchor date; transitional: an applied transitional clause excludes
    its version and later ones (unless lenity then applies a later, lighter version); dependency: given the predicted version of the referenced rule,
    the version this rule must take; lenity: never heavier than the version reached at the
    violation date; decision: the decision follows from the predicted versions.
    """
    rules = {r["id"]: r for r in data["rules"]}
    out = []
    for rid in sorted(rules, key=key):
        r, s = rules[rid], res["seq"][rid]
        visible = [vid for _, vid in s]
        if known_at is not None and len(visible) < len(r["versions"]):
            out.append({"type": "cutoff", "rule": rid, "allowed": visible})
        if res["versions"][rid] == INSUFFICIENT:
            continue
        start = {vid: f for f, vid in s}
        limit = res["dates"][r["anchor"]]
        if r["lenity"]:
            limit = max(limit, res["dates"][r["lenity"]["event"]])
        allowed = [vid for f, vid in s if f <= limit]
        if len(allowed) < len(visible):
            out.append({"type": "order", "rule": rid, "allowed": allowed})
        moved = [v["clause"]["id"] for v in r["versions"] if v["clause"] and v["clause"]["id"] in res["fired"]]
        if r["lenity"] and r["lenity"]["id"] in res["fired"]:
            moved.append(r["lenity"]["id"])
        if not moved:
            out.append({"type": "interval", "rule": rid, "allowed": [res["base"][rid]]})
        for v in r["versions"]:
            c = v["clause"]
            lenient = r["lenity"] and r["lenity"]["id"] in res["fired"]  # lenity may move forward again
            if c and c["type"] == "transitional" and c["id"] in res["fired"] and not lenient:
                out.append({"type": "transitional", "rule": rid, "clause": c["id"],
                            "allowed": [vid for f, vid in s if f < start[v["id"]]]})
            if c and c["type"] == "exemption" and c["id"] in res["evaluated"]:
                other = rules[c["rule"]]
                table = {pv: resolve(data, known_at, override={
                    other["id"]: data["facts"][other["fact"]] >= res["values"][pv]["value"]})["versions"][rid]
                    for _, pv in res["seq"][other["id"]]}
                out.append({"type": "dependency", "rule": rid, "on": other["id"], "clause": c["id"], "table": table})
        if r["lenity"]:
            ceiling = res["values"][res["chain"][rid]]["value"]
            out.append({"type": "lenity", "rule": rid,
                        "allowed": [vid for vid in visible if res["values"][vid]["value"] <= ceiling]})
    out += [{"type": "decision", "decision": d} for d in sorted(res["decisions"], key=key)]
    return out


def decision_for(data, known_at, versions):
    """Decisions implied by a (predicted) version vector, or None if it names unknown versions."""
    _, values, _ = snapshot(data, known_at)
    recorded = {v["id"]: v["value"] for r in data["rules"] for v in r["versions"]}
    outcomes = {}
    for r in data["rules"]:
        vid = versions.get(r["id"])
        if vid == INSUFFICIENT:
            outcomes[r["id"]] = INSUFFICIENT
            continue
        if vid not in recorded or not vid.startswith(r["id"] + "."):
            return None
        value = values[vid]["value"] if vid in values else recorded[vid]
        outcomes[r["id"]] = data["facts"][r["fact"]] >= value if r["kind"] == "gate" else value
    return decide(data, outcomes)


def derive(data):
    """Gold labels for one case input."""
    known_at = data["question"]["known_at"]
    res = resolve(data, known_at)
    intervals = {vid: [iso(f), iso(s[i + 1][0]) if i + 1 < len(s) else None]
                 for s in res["seq"].values() for i, (f, vid) in enumerate(s)}
    return {"known_at": known_at, "anchors": res["anchors"], "versions": res["versions"],
            "acceptable_versions": [res["versions"]],  # the semantics admits one vector; kept as a list
            "intervals": dict(sorted(intervals.items(), key=lambda x: key(x[0]))),
            "outcomes": res["outcomes"], "decisions": res["decisions"], "fired": res["fired"],
            "evidence": res["evidence"], "propagation": propagation(data, known_at),
            "constraints": constraints(data, res, known_at)}

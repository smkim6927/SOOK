"""Independent validation of a built SOOK-JTD release. Run it before any main experiment.

  PYTHONPATH=. python scripts/validate_jtd.py [--data data/processed/jtd] [--report PATH] [--json PATH]

Every case of every *.jsonl in the directory is checked with code the generator does not use. The
generator's own measure() and the resolver are not called; the input is the text read back by the
strict reader, and labels come from the independent checker.

  text      each language's stored text, read by render.parse, equals the stored structured input
  labels    checker labels on the text-read input equal every gold field; the joint version vector is
            the only acceptable one (checker.check)
  factors   events, rules, versions, depth, order, exceptions, corrections and missing re-counted from
            the text-read input (order: input sets per rule; depth: exemption graph layered by
            repeated passes, cycles rejected) equal case["factors"]
  compound  the compound clause (k = order >= 2: on the first rule with k inputs, the transitional
            clause listing the most events, if exactly one does and no listed event has another
            role for the rule; else the status is None): the status recomputed from checker state
            equals factors["compound"]. fires (every listed event before the version start) / near_miss
            (exactly one is not) also require the predicted events to be pivotal: moving one listed
            event across the start changes the rule's version (checker) for every listed event if
            fires, for exactly the late one if near_miss; otherwise None. This tests "evaluated"
            behaviourally (a clause the selection never reached cannot be pivotal) without the
            resolver
  closure   moving an event outside the rule's input closure (its inputs and those of the rules its
            exemptions reference) across the same start never changes the rule's version

It also writes a distribution report: per file, counts by level, order, depth and compound status;
per k in the order sweep, the compound split, the spread of every other structural factor, the
share of rules whose gold is the newest version known at the cutoff, the majority decision label,
and for near misses where the late event is listed and what type it is (a k-specific or surface
shortcut would show here). Exit status 1 on any failure.
"""
import argparse
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.joint_dependency import checker  # noqa: E402
from benchmarks.joint_dependency.render import LANGS, parse  # noqa: E402

COUNTED = ("events", "rules", "versions", "depth", "order", "exceptions", "corrections", "missing")
SHOWN = 20


def cutoff(data):
    known_at = data["question"]["known_at"]
    return None if known_at is None else checker._n(known_at)


def text_input(case):
    """The structured view read from every language's text; ValueError unless all agree with input."""
    book = case["nl"]["book"]
    for lang in LANGS:
        back = parse(case["nl"][lang], lang, book)
        if back != case["input"]:
            raise ValueError(f"{lang}/{book} text reads back to a different structured view")
    return back


def recount(data):
    """Structural factors counted from scratch, and the inputs of each rule."""
    edges = []
    for r in data["rules"]:
        edges.append((r["id"], "event:" + r["anchor"]))
        if r["lenity"]:
            edges.append((r["id"], "event:" + r["lenity"]["event"]))
        for v in r["versions"]:
            c = v["clause"]
            if c is None:
                continue
            if c["type"] == "transitional":
                edges += [(r["id"], "event:" + e) for e in c["events"]]
            else:
                edges.append((r["id"], "rule:" + c["rule"]))
    order = Counter(rid for rid, _ in set(edges))
    refers = defaultdict(set)
    for rid, node in edges:
        if node.startswith("rule:"):
            refers[rid].add(node[5:])
    level, pending = {}, {r["id"] for r in data["rules"]}
    while pending:
        ready = {rid for rid in pending if refers[rid] <= set(level)}
        if not ready:
            raise ValueError(f"exemption cycle among {sorted(pending)}")
        for rid in ready:
            level[rid] = max((level[p] + 1 for p in refers[rid]), default=0)
        pending -= ready
    clauses = [v["clause"] for r in data["rules"] for v in r["versions"] if v["clause"]]
    reads = defaultdict(set)
    for rid, node in edges:
        reads[rid].add(node)
    return reads, {"events": len(data["events"]), "rules": len(data["rules"]),
            "versions": max(len(r["versions"]) for r in data["rules"]), "depth": max(level.values()),
            "order": max(order.values()), "exceptions": len(clauses) + sum(bool(r["lenity"]) for r in data["rules"]),
            "corrections": len(data["corrections"]), "missing": sum(e["date"] is None for e in data["events"])}


def closure(data, rid, skip=None):
    """Event ids that can affect rule `rid`: its own inputs and those of rules its exemptions
    reference, transitively; `skip` leaves out one clause's events (unless listed elsewhere too)."""
    rules = {r["id"]: r for r in data["rules"]}
    seen, todo, events = set(), [rid], set()
    while todo:
        r = rules[todo.pop()]
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        events.add(r["anchor"])
        if r["lenity"]:
            events.add(r["lenity"]["event"])
        for v in r["versions"]:
            c = v["clause"]
            if c and c["type"] == "exemption":
                todo.append(c["rule"])
            elif c and c["id"] != skip:
                events |= set(c["events"])
    return events


def focal(data, reads, k):
    """(rule id, clause, version start, status on dates) of the compound clause, or None if no rule has
    k inputs, or its rule has no transitional clause or several listing the most events. status:
    fires / near_miss, or None if a date or the start is unknown or two or more are late."""
    rid = next((r for r in (x["id"] for x in data["rules"]) if len(reads[r]) == k), None)
    rule = next((r for r in data["rules"] if r["id"] == rid), None)
    listed = [v for v in rule["versions"] if v["clause"] and v["clause"]["type"] == "transitional"] if rule else []
    sizes = Counter(len(v["clause"]["events"]) for v in listed)
    if not listed or sizes[max(sizes)] > 1:
        return None
    v = next(v for v in listed if len(v["clause"]["events"]) == max(sizes))
    if set(v["clause"]["events"]) & closure(data, rid, skip=v["clause"]["id"]):
        return None
    dates, starts, _, _ = checker._state(data, cutoff(data))
    start, when = starts.get(v["id"]), [dates.get(e) for e in v["clause"]["events"]]
    late = None if start is None or None in when else sum(d >= start for d in when)
    return rid, v["clause"], start, {0: "fires", 1: "near_miss"}.get(late)


def moved(data, event_id, new_day):
    """The input with event `event_id` dated `new_day` in every record (event and date corrections)."""
    out = copy.deepcopy(data)
    for e in out["events"]:
        if e["id"] == event_id:
            e["date"] = checker._text(new_day)
    for c in out["corrections"]:
        if c["field"] == "date" and c["target"] == event_id:
            c["value"] = checker._text(new_day)
    return out


def across(day, start):
    return start if day is None or day < start else start - 1


def pivotal(data, rid, clause, start, status):
    """(pivotal failures, closure failures) for one clause whose dates give `status`."""
    cut = cutoff(data)
    dates = checker._state(data, cut)[0]
    before = checker._evaluate(data, cut)["versions"][rid]

    def changes(event_id):
        """Does moving the event across `start` change the rule's version? None if the moved input has
        no defined labels (it anchors a rule with no version in force on the new day)."""
        try:
            after = checker._evaluate(moved(data, event_id, across(dates.get(event_id), start)), cut)
        except checker.Disagreement as exc:
            if "no version in force" in str(exc):
                return None
            raise
        return after["versions"][rid] != before

    masked, leaks = [], []
    for e in clause["events"]:
        expect, got = status == "fires" or dates[e] >= start, changes(e)
        if got != expect:
            masked.append(f"moving {e} {'gave no labels' if got is None else 'did not change' if expect else 'changed'} "
                          f"{rid}")
    inside = closure(data, rid)
    for e in data["events"]:
        if e["id"] not in inside and changes(e["id"]):
            leaks.append(f"{rid}: moving {e['id']}, outside its inputs, changed the version")
    return masked, leaks


def validate(case):
    """(failures, facts) for one case."""
    fails, facts = [], {}
    try:
        data = text_input(case)
    except (ValueError, KeyError, AttributeError, TypeError) as exc:
        return [("text", str(exc))], facts
    try:
        checker.check({**case, "input": data})
    except checker.Disagreement as exc:
        fails.append(("labels", str(exc)))
    try:
        reads, counted = recount(data)
    except ValueError as exc:
        return fails + [("factors", str(exc))], facts
    for f in COUNTED:
        if counted[f] != case["factors"][f]:
            fails.append(("factors", f"{f}: recounted {counted[f]} vs recorded {case['factors'][f]}"))
    k = counted["order"]
    if k >= 2:
        found = focal(data, reads, k)
        status, why = found[3] if found else None, ""
        if status:
            facts["pivotal_clauses"] = 1
            masked, leaks = pivotal(data, *found)
            fails += [("closure", msg) for msg in leaks]
            if masked:
                status, why = None, f" ({found[1]['id']} {found[3]} on dates, but {'; '.join(masked)})"
        facts["compound"] = status
        if status == "near_miss":
            rid, clause, start, _ = found
            dates = checker._state(data, cutoff(data))[0]
            late = next(i for i, e in enumerate(clause["events"]) if dates[e] >= start)
            kinds = {e["id"]: e["type"] for e in data["events"]}
            facts["late"] = (late, kinds[clause["events"][late]])
        if status != case["factors"].get("compound"):
            fails.append(("compound", f"recomputed {status}{why} vs recorded {case['factors'].get('compound')}"))
    cut = cutoff(data)
    starts = checker._state(data, cut)[1]
    newest = {r["id"]: max(((starts[v["id"]], v["id"]) for v in r["versions"] if v["id"] in starts), default=(0, None))[1]
              for r in data["rules"]}
    facts["newest"] = [case["gold"]["versions"][rid] == vid for rid, vid in newest.items()]
    facts["d1"] = case["gold"]["decisions"]["D1"]["label"]
    return fails, facts


def spread(values):
    c = Counter(values)
    return ", ".join(f"{k}:{n}" for k, n in sorted(c.items(), key=lambda kv: str(kv[0])))


def report(stats, sweep):
    lines = ["# SOOK-JTD validation", ""]
    total = sum(s["cases"] for s in stats.values())
    bad = sum(sum(s["failures"].values()) for s in stats.values())
    lines += [f"cases {total}, failures {bad} ({'PASS' if not bad else 'FAIL'})", "",
              "| file | cases | text | labels | factors | compound | closure | clauses tested | order | depth | compound status |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in stats.items():
        f = s["failures"]
        lines.append(f"| {name} | {s['cases']} | " + " | ".join(str(f.get(c, 0)) for c in
                     ("text", "labels", "factors", "compound", "closure"))
                     + f" | {s['pivotal_clauses']} | {spread(s['order'])} | {spread(s['depth'])} | {spread(s['compound'])} |")
    lines += ["", "## Levels", "", "| file | levels |", "|---|---|"]
    lines += [f"| {name} | {spread(s['level'])} |" for name, s in stats.items()]
    if sweep:
        lines += ["", "## Order sweep: shortcut check per k", "",
                  "Every other structural factor must take one value; `newest` is the share of rules whose gold "
                  "version is the newest known at the cutoff (what a latest-version heuristic answers); `D1 major` "
                  "is the share of the most common D1 label.", "",
                  "| k | cases | compound | other factors (distinct values) | newest | D1 major | D1 labels | "
                  "near miss: late event's position | near miss: late event's type |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for k, rows in sorted(sweep.items()):
            other = {f: sorted({r["factors"][f] for r in rows}, key=str) for f in COUNTED if f != "order"}
            varied = {f: v for f, v in other.items() if len(v) > 1}
            newest = [x for r in rows for x in r["newest"]]
            labels = Counter(r["d1"] for r in rows)
            lines.append(f"| {k} | {len(rows)} | {spread(r['compound'] for r in rows)} | "
                         f"{'constant' if not varied else varied} | {sum(newest) / len(newest):.2f} | "
                         f"{labels.most_common(1)[0][1] / len(rows):.2f} | {spread(r['d1'] for r in rows)} | "
                         f"{spread(r['late'][0] + 1 for r in rows if r['late'])} | {spread(r['late'][1] for r in rows if r['late'])} |")
    shown = [(name, kind, msg) for name, s in stats.items() for kind, msg in s["examples"]]
    if shown:
        lines += ["", "## First failures", ""] + [f"- `{name}` {kind}: {msg}" for name, kind, msg in shown[:SHOWN]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/jtd")
    parser.add_argument("--report", type=Path, help="markdown report (default: <data>/validation.md)")
    parser.add_argument("--json", type=Path, help="counts as JSON (default: <data>/validation.json)")
    args = parser.parse_args(argv)
    stats, sweep = {}, defaultdict(list)
    for path in sorted(args.data.glob("*.jsonl")):
        s = stats[path.stem] = {"cases": 0, "failures": Counter(), "examples": [], "pivotal_clauses": 0,
                                "order": [], "depth": [], "compound": [], "level": []}
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                case = json.loads(line)
                fails, facts = validate(case)
                s["cases"] += 1
                s["pivotal_clauses"] += facts.get("pivotal_clauses", 0)
                for kind, msg in fails:
                    s["failures"][kind] += 1
                    if len(s["examples"]) < SHOWN:
                        s["examples"].append((kind, f"{case['case_id']}: {msg}"))
                for f in ("order", "depth"):
                    s[f].append(case["factors"][f])
                s["compound"].append(case["factors"].get("compound"))
                s["level"].append(case["level"])
                if path.stem == "sweep-order" and "newest" in facts:
                    sweep[case["factors"]["order"]].append({"factors": case["factors"], "compound": facts.get("compound"),
                                                            "newest": facts["newest"], "d1": facts["d1"],
                                                            "late": facts.get("late")})
        print(f"{path.stem}: {s['cases']} cases, failures {dict(s['failures']) or 0}", flush=True)
    if not stats:
        parser.error(f"no *.jsonl in {args.data}")
    text = report(stats, sweep)
    (args.report or args.data / "validation.md").write_text(text, encoding="utf-8")
    counts = {name: {**{k: v for k, v in s.items() if k not in ("order", "depth", "compound", "level")},
                     "failures": dict(s["failures"]), "order": dict(Counter(map(str, s["order"]))),
                     "depth": dict(Counter(map(str, s["depth"]))), "compound": dict(Counter(map(str, s["compound"]))),
                     "level": dict(Counter(s["level"]))} for name, s in stats.items()}
    (args.json or args.data / "validation.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    failed = sum(sum(s["failures"].values()) for s in stats.values())
    print(f"{'FAIL' if failed else 'PASS'}: {failed} failures; report {args.report or args.data / 'validation.md'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

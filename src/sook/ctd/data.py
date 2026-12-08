"""SOOK-JTD cases as model inputs and training targets, kept strictly apart.

`observe(data, texts, visibility)` is the only function that makes features. It receives the
observable record (`case["input"]`, or an LLM's transcription of the case text for the
natural-language track) and the text line of each record, never the case: gold versions, gold
anchors, gold evidence, constraints, labels, factors and counterfactual edits cannot reach it.
`targets(case, observed)` reads gold only to make training targets and evaluation keys.

Two tracks, never to be conflated:
  structured     observable structured metadata (the case's structured view)
  nl_extracted   the structure an LLM transcribed from the case text (evaluation/jtd_llm.py
                 extract mode), with the text lines of the original case; not end-to-end NL
                 reasoning either, since the transcription is an explicit intermediate structure

What is observable at the question's cutoff (visibility "as_known", the default): a record logged
after the cutoff is not a feature. A rule version issued after the cutoff is not a candidate, and
neither it nor its clauses count anywhere: dependency references (exemption clauses naming another
rule) and the dependency levels they give are built from visible versions only. An event logged
after the cutoff stays only as "date unknown" where a visible rule or clause refers to it; a
correction logged after it is dropped. The model gets the text line of a record only if the record
is one of its items (or an asked rule), so a hidden record's existence, id or line is never shown
unless a visible record names it. With visibility "all" every record is a feature and carries its
logging day relative to the cutoff, so the model has to learn the cutoff itself.
FEATURES names this featurisation; it is part of run identities (train.py), so a change of the
features never resumes or reuses a run made with the old ones.

Candidates (no gold): for each rule the question asks about, its visible versions plus
"insufficient". Each candidate is scored with an evidence set: every record of the rule (its
anchor event, versions, clauses, clause events, lenity clause and event, corrections of any of
them) with features computed relative to that candidate (time differences to the candidate's
start and end, to the clause owner's start, to the anchor and lenity dates and to the cutoff;
position and value relative to the candidate). An exemption clause carries the referenced rule's
predicted pass probability, filled in by the model at run time from its own predictions of that
rule (rules are scored in dependency order), never from gold.
"""
from dataclasses import dataclass, field
from datetime import date
import json
import math
from pathlib import Path
import re

FEATURES = "ctd-features-v2"   # v2: visible-only dependency references, item-only texts
INSUFFICIENT = "insufficient"
ROLES = ("pad", "anchor", "candidate", "version_above", "version_below", "version", "clause_transitional",
         "clause_exemption", "clause_lenity", "clause_event", "lenity_event", "correction", "insufficient")
OPS = ("none_op", "all", "any", "at_least", "none", "exemption", "lenity")
D1_LABELS = ("grant", "grant_capped", "reject", INSUFFICIENT)
D2_LABELS = ("none", "clawback", "revoke", INSUFFICIENT)
EPOCH = date(2000, 1, 1).toordinal()
ID = re.compile(r"[A-Z]\d+(?:\.v\d+)?")

# numeric feature layout (temporal.py reads it by name)
DELTAS = ("candidate_start", "candidate_end", "owner_start", "anchor", "lenity", "cutoff")
NUMERIC = (
    [f"{d}_{part}" for d in DELTAS for part in ("sign", "scaled", "missing")]
    + ["abs_years", "abs_sin", "abs_cos", "date_missing", "position", "above", "below", "is_candidate",
       "owner_is_candidate", "owner_above", "value_vs_candidate_sign", "value_vs_candidate", "value_abs", "passes",
       "is_gate", "clause_size", "clause_min", "corrected", "is_correction", "exempt_pass", "exempt_unknown",
       "logged_after_cutoff"]
)
COL = {name: i for i, name in enumerate(NUMERIC)}
TIME_COLUMNS = [COL[f"{d}_{p}"] for d in DELTAS for p in ("sign", "scaled", "missing")] + [
    COL["abs_years"], COL["abs_sin"], COL["abs_cos"], COL["date_missing"], COL["logged_after_cutoff"]]


def _n(text):
    return None if text is None else date.fromisoformat(text).toordinal()


def _delta(a, b):
    """[sign, scaled, missing] of a - b in days (scaled by a year and clipped)."""
    if a is None or b is None:
        return [0.0, 0.0, 1.0]
    d = a - b
    return [float((d > 0) - (d < 0)), max(-5.0, min(5.0, d / 365.0)), 0.0]


def item_texts(text):
    """{record id: its line} from a case text (facts keyed "fact:<n>"); records are found by the
    first id on the line, so the map works for every phrasebook."""
    out, facts = {}, 0
    for line in text.split("\n"):
        m = ID.search(line)
        if m is None:
            if "=" in line or ":" in line:
                out[f"fact:{facts}"] = line.strip()
                facts += 1
            continue
        out.setdefault(m.group(0), line.strip())
    return out


@dataclass
class Item:
    """One record in one candidate's evidence set: its text key, role, operator and numbers."""
    key: str                     # record id (text lookup and evidence id)
    role: int
    op: int
    numeric: list
    ref_rule: str = ""           # exemption clause: the referenced rule (pass probability filled at run time)


@dataclass
class Candidate:
    rule: str
    version: str                 # version id or "insufficient"
    items: list
    passes: float = 0.0          # gate rule: does this version's threshold let the fact pass (observable)


@dataclass
class Observed:
    """Everything a model may see of one case."""
    rules: list                  # rule ids the question asks about, in dependency order
    level: dict                  # rule id -> dependency level (exemption references come first)
    refs: dict                   # rule id -> referenced rule ids
    groups: dict                 # rule id -> [Candidate]
    texts: dict                  # record id -> text line
    gate: dict                   # rule id -> is a threshold rule
    decisions: list
    lenity_rules: list = field(default_factory=list)


def _visible(data, visibility):
    """The record as known at the cutoff: (dates, starts, values, existing versions, corrections, cutoff, logged)."""
    cut = _n(data["question"]["known_at"])
    ok = lambda day: visibility == "all" or cut is None or day <= cut  # noqa: E731
    logged = {}
    dates = {}
    for e in data["events"]:
        logged[e["id"]] = _n(e["recorded"])
        dates[e["id"]] = _n(e["date"]) if ok(_n(e["recorded"])) else None
    versions = {}
    for r in data["rules"]:
        for v in r["versions"]:
            logged[v["id"]] = _n(v["promulgated"])
            if ok(_n(v["promulgated"])):
                versions[v["id"]] = {"start": _n(v["effective_from"]), "value": v["value"], "rule": r["id"]}
    fixes = [c for c in data["corrections"] if ok(_n(c["recorded"]))]
    for c in data["corrections"]:
        logged[c["id"]] = _n(c["recorded"])
    return dates, versions, fixes, cut, logged


def observe(data, texts, visibility="as_known"):
    """Model inputs for one case from its observable record and record texts (see module doc)."""
    dates, versions, fixes, cut, logged = _visible(data, visibility)
    facts = data["facts"]
    rules = {r["id"]: r for r in data["rules"]}
    # only a version known at the cutoff can make one rule depend on another
    refs = {rid: sorted({v["clause"]["rule"] for v in r["versions"]
                         if v["id"] in versions and v["clause"] and v["clause"]["type"] == "exemption"})
            for rid, r in rules.items()}
    unknown = sorted({x for xs in refs.values() for x in xs} - set(rules))
    if unknown:
        raise ValueError(f"exemption clauses name unknown rules {unknown}")
    level = {}
    while len(level) < len(rules):
        ready = [rid for rid in rules if rid not in level and all(x in level for x in refs[rid])]
        if not ready:
            raise ValueError("exemption references form a cycle")
        for rid in ready:
            level[rid] = max((level[x] + 1 for x in refs[rid]), default=0)
    asked = sorted(data["question"]["rules"], key=lambda rid: (level[rid], rid))
    fixed = {}
    for c in fixes:
        fixed.setdefault(c["target"], []).append(c)
    groups = {}
    for rid in asked:
        r = rules[rid]
        visible = sorted((versions[v["id"]]["start"], i, v) for i, v in enumerate(r["versions"]) if v["id"] in versions)
        order = [v["id"] for _, _, v in visible]
        starts = {v["id"]: s for s, _, v in visible}
        cands = [(vid, starts[vid], (starts[order[k + 1]] if k + 1 < len(order) else None), k)
                 for k, vid in enumerate(order)] + [(INSUFFICIENT, None, None, None)]
        anchor = dates.get(r["anchor"])
        lenity_day = dates.get(r["lenity"]["event"]) if r["lenity"] else None
        group = []
        for vid, start, end, pos in cands:
            value_c = versions[vid]["value"] if vid in versions else None
            items = []

            where = {}  # record id -> (owner start, owner position): a correction is read where its target is

            def add(key, role, op, day, *, owner=None, owner_pos=None, value=None, size=0, need=0, ref_rule="",
                    correction=False, corrected=False):
                where.setdefault(key, (owner, owner_pos))
                row = []
                for ref in (start, end, owner, anchor, lenity_day, cut):
                    row += _delta(day, ref)
                years = 0.0 if day is None else (day - EPOCH) / 365.25
                phase = 0.0 if day is None else 2 * math.pi * ((day - EPOCH) % 365.25) / 365.25
                row += [years / 30.0, math.sin(phase) if day is not None else 0.0,
                        math.cos(phase) if day is not None else 0.0, float(day is None)]
                rel = None if pos is None or owner_pos is None else owner_pos - pos
                row += [0.0 if rel is None else max(-4, min(4, rel)) / 4.0, float(rel is not None and rel > 0),
                        float(rel is not None and rel < 0), float(role == ROLES.index("candidate")),
                        float(rel == 0), float(rel is not None and rel > 0)]
                if value is not None and value_c is not None:
                    diff = value - value_c
                    row += [float((diff > 0) - (diff < 0)), max(-3.0, min(3.0, diff / max(abs(value_c), 1)))]
                else:
                    row += [0.0, 0.0]
                gate = r["kind"] == "gate"
                row.append(0.0 if value is None else max(-3.0, min(3.0, (
                    (facts.get(r["fact"], 0) - value) / 20.0 if gate else value / max(facts.get("base", 1), 1)
                    if r["kind"] == "cap" else value / 100.0))))
                passes = float(gate and value is not None and facts.get(r["fact"], 0) >= value)
                late = visibility == "all" and cut is not None and logged.get(key, cut) > cut
                row += [passes, float(gate), size / 5.0, need / 5.0, float(corrected), float(correction), 0.0, 0.0,
                        float(late)]
                items.append(Item(key, role, op, row, ref_rule))

            if vid == INSUFFICIENT:
                add(INSUFFICIENT, ROLES.index("insufficient"), 0, None)
            add(r["anchor"], ROLES.index("anchor"), 0, anchor, corrected=r["anchor"] in fixed)
            for s, i, v in visible:
                k = order.index(v["id"])
                role = ("version" if pos is None else "candidate" if v["id"] == vid
                        else "version_above" if k > pos else "version_below")
                add(v["id"], ROLES.index(role), 0, s, owner=s, owner_pos=k, value=v["value"], corrected=v["id"] in fixed)
                c = v["clause"]
                if c is None:
                    continue
                if c["type"] == "transitional":
                    op = OPS.index(c.get("op", "all"))
                    add(c["id"], ROLES.index("clause_transitional"), op, s, owner=s, owner_pos=k,
                        size=len(c["events"]), need=c.get("min") or 0)
                    for e in c["events"]:
                        add(e, ROLES.index("clause_event"), op, dates.get(e), owner=s, owner_pos=k, corrected=e in fixed)
                else:
                    add(c["id"], ROLES.index("clause_exemption"), OPS.index("exemption"), s, owner=s, owner_pos=k,
                        ref_rule=c["rule"])
            if r["lenity"]:
                add(r["lenity"]["id"], ROLES.index("clause_lenity"), OPS.index("lenity"), lenity_day)
                add(r["lenity"]["event"], ROLES.index("lenity_event"), OPS.index("lenity"), lenity_day,
                    corrected=r["lenity"]["event"] in fixed)
            reads = {it.key for it in items}
            for target in sorted(t for t in fixed if t in reads):
                owner, owner_pos = where[target]
                for c in fixed[target]:
                    if c["field"] == "value":
                        add(c["id"], ROLES.index("correction"), 0, None, value=c["value"], correction=True,
                            owner_pos=owner_pos)
                    else:
                        add(c["id"], ROLES.index("correction"), 0, _n(c["value"]), correction=True,
                            owner=owner, owner_pos=owner_pos)
            gate_pass = float(r["kind"] == "gate" and value_c is not None and facts.get(r["fact"], 0) >= value_c)
            group.append(Candidate(rid, vid, items, gate_pass))
        groups[rid] = group
    # the lines the model reads: its items' and the asked rules'; a record logged after the cutoff that
    # a visible record names keeps only a placeholder (its line would show what is not yet known)
    hidden = {k for k, day in logged.items() if visibility == "as_known" and cut is not None and day > cut}
    read = {it.key for group in groups.values() for c in group for it in c.items} | set(asked)
    shown = {k: (f"{k}: unknown at the cutoff" if k in hidden else texts[k]) for k in sorted(read)
             if k in hidden or k in texts}
    return Observed(rules=asked, level={rid: level[rid] for rid in asked}, refs={rid: refs[rid] for rid in asked},
                    groups=groups, texts=shown, gate={rid: rules[rid]["kind"] == "gate" for rid in asked},
                    decisions=list(data["question"]["decisions"]),
                    lenity_rules=[rid for rid in asked if rules[rid]["lenity"]])


def targets(case, observed):
    """Training targets and evaluation keys from gold (never an input to `observe`)."""
    gold = case["gold"]
    positives = {}
    for rid in observed.rules:
        allowed = {vec[rid] for vec in gold["acceptable_versions"]}
        positives[rid] = [float(c.version in allowed) for c in observed.groups[rid]]
    d = gold["decisions"]
    return {"positives": positives, "evidence": set(gold["evidence"]),
            "d1": D1_LABELS.index(d["D1"]["label"]) if "D1" in d else -1,
            "d2": D2_LABELS.index(d["D2"]["label"]) if "D2" in d else -1}


def read_transcriptions(run, split, condition="extract"):
    """{case id: transcribed structure, or None where the LLM's reply was unusable} for every case
    an evaluation/jtd_llm.py run (extract mode) attempted."""
    out = {}
    path = Path(run) / condition / split / "predictions.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        out[row["case_id"]] = (row.get("diagnostics") or {}).get("transcription")
    return out


@dataclass
class Example:
    case_id: str
    family_id: str
    split: str
    observed: Observed
    target: dict
    valid: bool = True           # False: no usable observable record (an unusable transcription)


def load_examples(cases, *, visibility="as_known", lang="en", transcriptions=None):
    """Examples for the structured track, or for the nl_extracted track when `transcriptions` maps
    case id -> transcribed structure. A case without a usable transcription is kept, marked invalid,
    with no candidates: it predicts nothing, so it scores as wrong and stays in every denominator."""
    out = []
    for case in cases:
        texts = item_texts(case["nl"][lang])
        source = case["input"] if transcriptions is None else transcriptions.get(case["case_id"])
        try:
            observed = observe(source, texts, visibility) if source is not None else None
        except (ValueError, KeyError, TypeError) as exc:  # a transcription the featurizer cannot read
            observed = None
            if transcriptions is None:
                raise exc
        valid = observed is not None
        if observed is None:
            observed = Observed(rules=[], level={}, refs={}, groups={}, texts={}, gate={}, decisions=[])
        out.append(Example(case["case_id"], case["family_id"], case["split"], observed, targets(case, observed),
                           valid))
    return out

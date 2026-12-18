"""SOOK-JTD with an open LLM, scored deterministically (no judge): direct answers and extract-then-execute.

  python -m evaluation.jtd_llm --data data/processed/jtd --splits test_iid test_heldout \
      --modes direct extract --lang en --model Qwen/Qwen3-8B --output RUN [--limit N]

Modes (one generation per case and mode):
  direct   the case text with render.instructions (by phrasebook); the reply's JSON object is the
           prediction (T0)
  cot      the same, reasoning first and the JSON object last (T1)
  extract  the model only transcribes the case into the structured view (EXTRACT); the resolver
           executes the transcription (T3). Scored as three conditions: `extract` as transcribed;
           `extract_oracle_anchor` with each rule's anchor event, that event's record and the date
           corrections of that event taken from the gold structure, which separates reading the
           anchor from reading everything else; and `extract_oracle_clause` with every rule's
           lenity clause and every version's clause (transitional or exemption) taken from the gold
           structure, which separates reading the clauses from reading the dated records. Oracle
           conditions use gold and are diagnostics, never baselines.
  guided   extract with a line-to-JSON glossary and a worked example of the neutral phrasebook
           (release v2 text only): conditions `guided`, `guided_retry` and `guided_oracle_clause`
  staged   extract, then a second pass that copies only the override and clause lines for the rule and
           version ids of the first pass, merged into it (release v2 text only): `staged`, `staged_retry`
  solve    oracle reading: the instructions and the gold structured view (schema_view of the case input)
           instead of the text, answered directly like `direct`; `solve_cot` reasons first. Compared
           with direct and cot it separates reading the case from reasoning over it (RQ2). Diagnostic.
  `<mode>_retry`: a transcription that has no JSON object, does not fit the schema or cannot be
  executed is asked for once more with the previous answer and the error message (the transcription
  prompt of the mode: guided for guided, extract for staged); every other case keeps its first answer.
  Prompts and token budgets of the original modes are unchanged, so their cached replies stay valid;
  --reuse RUN reads cached replies from earlier runs (read-only) and copies them into --output.

A reply with no JSON object, a transcription that does not fit the schema, or one the resolver
cannot execute is an empty prediction (every output wrong) and is counted by cause, with the error
types (schema_error_types, execute_error_types). Transcription errors are split by kind
(transcription_errors): absent (the record is not transcribed), missing (a clause or lenity clause
left out), spurious (one added where there is none) and wrong:<field> (both present, a field differs). Writes
RUN/config.json and, per condition and split, replies.jsonl (reused on a rerun with the same
model, revision, language, prompts and context length), predictions.jsonl and metrics.json: joint_metrics.summarize, joint exact match by level and
by k x compound-clause status, and for extract conditions transcription accuracy per field. W&B is
opt-in (src/sook/tracking.py): one run per condition and split, its id derived from the config.
"""
import argparse
import copy
from datetime import date
import hashlib
import json
from pathlib import Path

from benchmarks.joint_dependency.render import (FACT_NAMES, INSTRUCTIONS, INSTRUCTIONS_NEUTRAL, RULE_NAMES, TEMPLATES,
                                                 instructions, render, show_value)
from benchmarks.joint_dependency.resolver import derive
from evaluation.bench_qa import repo_commit
from evaluation.joint_metrics import by_factor, score_all, summarize
from sook.tracking import progress, tracking

COT = {"en": "\n\nThink step by step first. End your reply with the JSON object.",
       "ko": "\n\n먼저 단계별로 따져 본 다음, 답의 마지막에 JSON 하나를 쓴다."}
EXTRACT = {
    "en": """Transcribe this subsidy case file into one JSON object. Do not decide anything; copy what is written.
{"facts": {"requested_amount": <integer, units of 10,000 KRW>, "<other fact name as written>": <number>},
 "events": [{"id": "E1", "date": "YYYY-MM-DD" or null if no date is given, "recorded": "YYYY-MM-DD"}],
 "rules": [{"id": "R1", "kind": "threshold" | "rate" | "cap" | "clawback",
            "fact": "<for a threshold rule, the fact it tests, named as under the facts>" or null,
            "anchor": "<id of the event whose date selects the version>",
            "lenity": {"id": "X2", "event": "E5"} or null,
            "versions": [{"id": "R1.v1", "promulgated": "YYYY-MM-DD", "effective": "YYYY-MM-DD", "value": <number>,
                          "clause": null or {"id": "X1", "type": "transitional", "events": ["E1", "E2"]}
                                    or {"id": "X3", "type": "exemption", "rule": "R2"}}]}],
 "corrections": [{"id": "C1", "recorded": "YYYY-MM-DD", "target": "E2" or "R1.v2", "field": "date" | "effective" | "value",
                  "value": "YYYY-MM-DD" or <number>}],
 "question": {"cutoff": "YYYY-MM-DD" or null, "rules": ["R1"], "decisions": ["D1"], "corrections": ["C1"]}}
Money is in units of 10,000 KRW (KRW 36,000,000 -> 3600; 3,600만 원 -> 3600); rates are percent numbers (40% -> 40).
"cutoff" is the date up to which records may be used, or null if all records are used. Answer with the JSON object only.""",
    "ko": """이 보조금 사건 기록을 JSON 하나로 옮겨 적는다. 아무것도 판단하지 말고 적힌 것을 옮긴다.
{"facts": {"requested_amount": <정수, 만 원 단위>, "<그 밖의 사실 이름, 적힌 그대로>": <숫자>},
 "events": [{"id": "E1", "date": "YYYY-MM-DD" 또는 날짜가 없으면 null, "recorded": "YYYY-MM-DD"}],
 "rules": [{"id": "R1", "kind": "threshold" | "rate" | "cap" | "clawback",
            "fact": "<기준 규정이면 검사하는 사실, 사실 목록의 이름 그대로>" 또는 null,
            "anchor": "<버전을 고르는 날짜의 사건 ID>",
            "lenity": {"id": "X2", "event": "E5"} 또는 null,
            "versions": [{"id": "R1.v1", "promulgated": "YYYY-MM-DD", "effective": "YYYY-MM-DD", "value": <숫자>,
                          "clause": null 또는 {"id": "X1", "type": "transitional", "events": ["E1", "E2"]}
                                    또는 {"id": "X3", "type": "exemption", "rule": "R2"}}]}],
 "corrections": [{"id": "C1", "recorded": "YYYY-MM-DD", "target": "E2" 또는 "R1.v2", "field": "date" | "effective" | "value",
                  "value": "YYYY-MM-DD" 또는 <숫자>}],
 "question": {"cutoff": "YYYY-MM-DD" 또는 null, "rules": ["R1"], "decisions": ["D1"], "corrections": ["C1"]}}
금액은 만 원 단위(KRW 36,000,000 -> 3600, 3,600만 원 -> 3600), 비율은 퍼센트 숫자(40% -> 40)이다.
"cutoff"는 기록을 쓸 수 있는 마지막 날짜, 모든 기록을 쓰면 null이다. JSON만 답한다.""",
}
EXTRACT_NEUTRAL = {  # release v2 (neutral phrasebook, clause operators); same schema as EXTRACT
    "en": EXTRACT["en"].replace("subsidy case file", "case file").replace(
        '{"id": "X1", "type": "transitional", "events": ["E1", "E2"]}',
        '{"id": "X1", "type": "transitional", "events": ["E1", "E2"], "op": "all" | "any" | "at_least" | "none", '
        '"min": <number, at_least only>}').replace(
        'Money is in units of 10,000 KRW (KRW 36,000,000 -> 3600; 3,600만 원 -> 3600); rates are percent numbers (40% -> 40).',
        'kind: threshold = a condition on an attribute, rate = multiplier, cap = upper bound, clawback = deduction rate; '
        '"requested_amount" is the base quantity. Numbers as written (8,700 units -> 8700; 40% -> 40).'),
    "ko": EXTRACT["ko"].replace("보조금 사건 기록", "사건 기록").replace(
        '{"id": "X1", "type": "transitional", "events": ["E1", "E2"]}',
        '{"id": "X1", "type": "transitional", "events": ["E1", "E2"], "op": "all" | "any" | "at_least" | "none", '
        '"min": <숫자, at_least만>}').replace(
        '금액은 만 원 단위(KRW 36,000,000 -> 3600, 3,600만 원 -> 3600), 비율은 퍼센트 숫자(40% -> 40)이다.',
        'kind: threshold = 속성 조건, rate = 배율, cap = 상한, clawback = 공제율. "requested_amount"는 기준량이다. '
        '숫자는 적힌 그대로(8,700 단위 -> 8700, 40% -> 40).'),
}
TOKENS = {"direct": 1024, "cot": 4096, "extract": 4096}  # part of the cache key of the original modes: keep
MORE_TOKENS = {"guided": 4096, "clauses": 2048, "retry": 4096}
CONDITIONS = {"direct": ("direct",), "cot": ("cot",),
              "extract": ("extract", "extract_oracle_anchor", "extract_oracle_clause"),
              "guided": ("guided", "guided_retry", "guided_oracle_clause"),
              "staged": ("staged", "staged_retry"), "solve": ("solve",), "solve_cot": ("solve_cot",)}
TRANSCRIBED = ("extract", "guided", "staged")  # modes whose reply is a transcription the resolver executes
# Oracle reading (RQ2): the model answers from the gold structured view instead of the text, so only the
# reasoning is left to it. Kept out of WORDS and MORE_TOKENS so the guided/staged cache keys stay valid.
SOLVE_TOKENS = {"solve": 1024, "solve_cot": 4096}
SOLVE = {
    "en": ('The case file is given below as a JSON object instead of text (a perfect transcription). '
           'facts: the attributes ("requested_amount" is the base quantity); events: date (null if not given) and '
           'recorded (the day it was logged); rules: kind threshold = condition rule on the attribute named in "fact", '
           'rate = multiplier, cap = upper bound, clawback = deduction rule; anchor = the anchor event; lenity = the '
           'override with its named event; versions: effective, promulgated (the day issued), value, clause '
           '(transitional = date clause over the listed events with operator op, "all" when absent; exemption = '
           'condition clause naming a rule); corrections: recorded, target, field, value; question: cutoff (null: use '
           'all records), the rules and outcomes to report and the corrections to list.'),
    "ko": ('사건 기록이 글 대신 아래 JSON으로 주어진다(완전한 전사). facts: 속성("requested_amount"는 기준량), events: date(없으면 '
           'null)와 recorded(기록일), rules: kind threshold = "fact"의 속성에 대한 조건 규칙, rate = 배율, cap = 상한, '
           'clawback = 공제율 규칙, anchor = 기준 사건, lenity = 지정 사건이 있는 우선 규칙, versions: effective(시행일), '
           'promulgated(공포일), value, clause(transitional = 나열 사건에 대한 날짜 조항, 연산자 op, 없으면 "all"; exemption = '
           '규칙을 지정한 조건 조항), corrections: recorded, target, field, value, question: cutoff(null이면 모든 기록), '
           '보고할 규칙과 결과, 나열할 정정.'),
}
KINDS = {"threshold": "gate", "rate": "rate", "cap": "cap", "clawback": "penalty"}
FIELDS = {"date": "date", "effective": "effective_from", "value": "value"}
EXAMPLE = {  # a hand-made case for the worked example of the guided prompt (not from any split)
    "facts": {"base": 5200, "score": 71},
    "events": [{"id": "E1", "type": "filed", "date": "2031-02-03", "recorded": "2031-02-04"},
               {"id": "E2", "type": "approved", "date": None, "recorded": "2031-03-10"},
               {"id": "E3", "type": "executed", "date": "2031-05-20", "recorded": "2031-05-21"},
               {"id": "E4", "type": "violation", "date": "2031-08-02", "recorded": "2031-09-01"}],
    "rules": [{"id": "R1", "kind": "gate", "fact": "score", "anchor": "E1", "lenity": None,
               "versions": [{"id": "R1.v1", "promulgated": "2030-11-01", "effective_from": "2031-01-01", "value": 60,
                             "clause": None},
                            {"id": "R1.v2", "promulgated": "2031-01-15", "effective_from": "2031-02-01", "value": 75,
                             "clause": {"id": "X1", "type": "transitional", "events": ["E1", "E2", "E3"],
                                        "op": "at_least", "min": 2}}]},
              {"id": "R2", "kind": "penalty", "fact": None, "anchor": "E4", "lenity": {"id": "X2", "event": "E3"},
               "versions": [{"id": "R2.v1", "promulgated": "2030-12-01", "effective_from": "2031-01-01", "value": 30,
                             "clause": None},
                            {"id": "R2.v2", "promulgated": "2031-06-01", "effective_from": "2031-07-01", "value": 50,
                             "clause": {"id": "X3", "type": "exemption", "rule": "R1"}}]}],
    "corrections": [{"id": "C1", "recorded": "2031-09-05", "target": "E4", "field": "date", "value": "2031-06-25"}],
    "question": {"known_at": "2031-09-03", "rules": ["R1", "R2"], "decisions": ["D1", "D2"], "corrections": ["C1"]},
}
WORDS = {
    "en": {"head": "How the lines of a case file map to the JSON (line -> JSON part):",
           "lenity_note": 'An override line belongs to the rule line above it; a rule without one has "lenity": null.',
           "clause_note": 'A fall-back line belongs to the version line directly above it; a version without one has '
                          '"clause": null.',
           "copy_note": 'List every event of a clause in the order written and copy every id exactly; "issued" is '
                        '"promulgated".',
           "example": "A worked example. Case file:", "its_json": "Its JSON:", "now": "Now the case file to transcribe:",
           "event": "<event name>",
           "clauses": 'Copy only the override lines and the fall-back lines of this case file into one JSON object. '
                      'Do not decide anything.\n'
                      '{"R1": {"lenity": null or {"id": "X2", "event": "E3"},\n'
                      '        "clauses": {"R1.v1": null or {"id": "X1", "type": "transitional", "events": ["E1", "E2"], '
                      '"op": "all" | "any" | "at_least" | "none", "min": <number, at_least only>}\n'
                      '                              or {"id": "X3", "type": "exemption", "rule": "R2"}}}}',
           "ask": "Give one entry for each of these rules and, inside it, one entry for each of its versions: {ids}. "
                  "Answer with the JSON object only.",
           "retry": "{prompt}\n\nYour previous answer:\n{previous}\n\nIt cannot be used: {error}\n"
                    "Return the corrected JSON object only.",
           "no_json": "the reply has no JSON object", "schema": "it does not fit the schema ({})",
           "execute": "the resolver cannot execute it ({})"},
    "ko": {"head": "사건 기록의 줄과 JSON의 대응(줄 -> JSON 부분):",
           "lenity_note": '우선 규칙 줄은 바로 위 규칙 줄에 속한다. 그런 줄이 없는 규칙은 "lenity": null이다.',
           "clause_note": '되돌림 줄은 바로 위 버전 줄에 속한다. 그런 줄이 없는 버전은 "clause": null이다.',
           "copy_note": '조항의 사건은 적힌 순서대로 모두 적고 ID는 그대로 옮긴다. "공포"는 "promulgated", '
                        '"시행"은 "effective"이다.',
           "example": "예시. 사건 기록:", "its_json": "JSON:", "now": "옮겨 적을 사건 기록:", "event": "<사건 이름>",
           "clauses": '이 사건 기록에서 우선 규칙 줄과 되돌림 줄만 JSON 하나로 옮겨 적는다. 아무것도 판단하지 않는다.\n'
                      '{"R1": {"lenity": null 또는 {"id": "X2", "event": "E3"},\n'
                      '        "clauses": {"R1.v1": null 또는 {"id": "X1", "type": "transitional", "events": ["E1", "E2"], '
                      '"op": "all" | "any" | "at_least" | "none", "min": <숫자, at_least만>}\n'
                      '                              또는 {"id": "X3", "type": "exemption", "rule": "R2"}}}}',
           "ask": "다음 규칙마다 항목 하나, 그 안에 버전마다 항목 하나를 쓴다: {ids}. JSON만 답한다.",
           "retry": "{prompt}\n\n이전 답:\n{previous}\n\n이 답은 쓸 수 없다: {error}\n고친 JSON만 답한다.",
           "no_json": "답에 JSON이 없다", "schema": "스키마에 맞지 않는다({})", "execute": "실행기가 실행하지 못한다({})"},
}
PARTS = ("facts.base", "events.date", "events.recorded", "rules.kind", "rules.anchor", "rules.lenity", "rules.fact",
         "versions.promulgated", "versions.effective_from", "versions.value", "versions.clause", "corrections",
         "question")


class SchemaError(ValueError):
    pass


def last_json(text):
    """The last top-level JSON object in `text`, or None. None too when the text ends inside an object that never
    closes (a reply cut by the token budget): the complete objects nested in it are not the answer."""
    decoder, found, i = json.JSONDecoder(), None, text.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
        except ValueError:
            if text.count("{", i) > text.count("}", i):  # shortcut: braces inside strings are counted too
                return None
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            found = obj
        i = text.find("{", end)
    return found


def answer(obj):
    """A direct reply's object as a prediction joint_metrics can score (wrong types become empty)."""
    obj = obj or {}
    pick = lambda name: obj.get(name) if isinstance(obj.get(name), dict) else {}  # noqa: E731
    strings = lambda xs: [str(x) for x in xs] if isinstance(xs, list) else []  # noqa: E731
    decisions = {str(d): {"label": v.get("label"), "amount": v.get("amount")} for d, v in pick("decisions").items()
                 if isinstance(v, dict)}
    confidence = obj.get("confidence")
    confidence = float(confidence) if isinstance(confidence, (int, float)) and 0 <= confidence <= 1 else None
    return {"anchors": {str(k): str(v) for k, v in pick("anchors").items()},
            "versions": {str(k): str(v) for k, v in pick("versions").items()}, "decisions": decisions,
            "propagation": {str(k): strings(v) for k, v in pick("propagation").items()},
            "evidence": strings(obj.get("evidence")), "confidence": confidence}


def _day(value, null=False):
    if value is None and null:
        return None
    try:
        return date.fromisoformat(value).isoformat()
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"not a date: {value!r}") from exc


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaError(f"not a number: {value!r}")
    return int(value) if float(value).is_integer() else value


def _clause(c):
    if c is None:
        return None
    if c.get("type") == "transitional":
        out = {"id": str(c["id"]), "type": "transitional", "events": [str(e) for e in c["events"]]}
        op = c.get("op") or "all"
        if op not in ("all", "any", "at_least", "none"):
            raise SchemaError(f"unknown operator {op!r}")
        if op != "all":
            out["op"] = op
            if op == "at_least":
                out["min"] = int(_number(c["min"]))
        return out
    if c.get("type") == "exemption":
        return {"id": str(c["id"]), "type": "exemption", "rule": str(c["rule"])}
    raise SchemaError(f"unknown clause {c!r}")


def to_input(obj):
    """The resolver's input from a transcription; SchemaError if a part is missing or malformed."""
    try:
        facts = dict(obj["facts"])
        data = {"facts": {"base": _number(facts.pop("requested_amount")), **{str(k): _number(v) for k, v in facts.items()}},
                "events": [{"id": str(e["id"]), "type": None, "date": _day(e.get("date"), null=True),
                            "recorded": _day(e["recorded"])} for e in obj["events"]],
                "rules": [], "corrections": [], "question": {}}
        for r in obj["rules"]:
            kind = KINDS[r["kind"]]
            data["rules"].append({
                "id": str(r["id"]), "kind": kind, "fact": str(r["fact"]) if kind == "gate" else None,
                "anchor": str(r["anchor"]),
                "lenity": {"id": str(r["lenity"]["id"]), "event": str(r["lenity"]["event"])} if r.get("lenity") else None,
                "versions": [{"id": str(v["id"]), "promulgated": _day(v["promulgated"]),
                              "effective_from": _day(v["effective"]), "value": _number(v["value"]),
                              "clause": _clause(v.get("clause"))} for v in r["versions"]]})
        for c in obj.get("corrections") or []:
            field = FIELDS[c["field"]]
            data["corrections"].append({"id": str(c["id"]), "recorded": _day(c["recorded"]), "target": str(c["target"]),
                                        "field": field,
                                        "value": _number(c["value"]) if field == "value" else _day(c["value"])})
        q = obj["question"]
        data["question"] = {"known_at": _day(q.get("cutoff"), null=True), "rules": [str(x) for x in q["rules"]],
                            "decisions": [str(x) for x in q["decisions"]],
                            "corrections": [str(x) for x in q.get("corrections") or []]}
    except (KeyError, TypeError, AttributeError) as exc:
        raise SchemaError(f"{type(exc).__name__}: {exc}") from exc
    return data


def oracle_anchor(data, gold):
    """`data` with each rule's anchor, that event's record and its date corrections from `gold`."""
    out, events = copy.deepcopy(data), {e["id"]: e for e in gold["events"]}
    anchors = {r["id"]: r["anchor"] for r in gold["rules"]}
    used = set()
    for r in out["rules"]:
        if r["id"] in anchors:
            r["anchor"] = anchors[r["id"]]
            used.add(r["anchor"])
    for eid in used:
        record = {**events[eid], "type": None}
        out["events"] = [e for e in out["events"] if e["id"] != eid] + [record]
    fixes = [c for c in gold["corrections"] if c["field"] == "date" and c["target"] in used]
    ids = {c["id"] for c in fixes}
    out["corrections"] = [c for c in out["corrections"] if c["id"] not in ids
                          and not (c["field"] == "date" and c["target"] in used)] + copy.deepcopy(fixes)
    return out


def oracle_clause(data, gold):
    """`data` with each transcribed rule's lenity clause and each transcribed version's clause from `gold`
    (records the transcription lacks stay lacking)."""
    out = copy.deepcopy(data)
    rules = {r["id"]: r for r in gold["rules"]}
    versions = {v["id"]: v for r in gold["rules"] for v in r["versions"]}
    for r in out["rules"]:
        if r["id"] in rules:
            r["lenity"] = copy.deepcopy(rules[r["id"]]["lenity"])
        for v in r["versions"]:
            if v["id"] in versions:
                v["clause"] = copy.deepcopy(versions[v["id"]]["clause"])
    return out


def _kind(mine, gold, present):
    """The kind of a clause transcription error."""
    if not present:
        return "absent"
    if gold is None:
        return "spurious"
    if mine is None:
        return "missing"
    keys = sorted(k for k in set(mine) | set(gold) if mine.get(k) != gold.get(k))
    return "wrong:" + ",".join(keys)


def execute(data):
    """Resolver labels for a transcription as a prediction (no confidence: the pipeline has none)."""
    gold = derive(data)
    return {k: gold[k] for k in ("anchors", "versions", "decisions", "propagation", "evidence")} | {"confidence": None}


def transcription(data, gold):
    """({part: (hits, total)}, extra items, {part: {error kind: count}}) comparing a transcription with
    the gold input by id (error kinds for the lenity and clause parts, see the module doc)."""
    out = {p: [0, 0] for p in PARTS}
    errors = {}

    def tally(part, ok):
        out[part][0] += bool(ok)
        out[part][1] += 1

    def kind(part, mine, want, present):
        if not present or mine != want:
            k = _kind(mine, want, present)
            errors.setdefault(part, {})[k] = errors.get(part, {}).get(k, 0) + 1

    tally("facts.base", data["facts"].get("base") == gold["facts"]["base"])
    events = {e["id"]: e for e in data["events"]}
    for e in gold["events"]:
        mine = events.get(e["id"], {})
        tally("events.date", e["id"] in events and mine.get("date") == e["date"])
        tally("events.recorded", mine.get("recorded") == e["recorded"])
    rules = {r["id"]: r for r in data["rules"]}
    versions = {v["id"]: v for r in data["rules"] for v in r["versions"]}
    for r in gold["rules"]:
        mine = rules.get(r["id"], {})
        tally("rules.kind", mine.get("kind") == r["kind"])
        tally("rules.anchor", mine.get("anchor") == r["anchor"])
        tally("rules.lenity", r["id"] in rules and mine.get("lenity") == r["lenity"])
        kind("rules.lenity", mine.get("lenity"), r["lenity"], r["id"] in rules)
        if r["kind"] == "gate":
            tally("rules.fact", mine.get("fact") in data["facts"] and data["facts"][mine["fact"]] == gold["facts"][r["fact"]])
        for v in r["versions"]:
            got = versions.get(v["id"], {})
            for f in ("promulgated", "effective_from", "value"):
                tally(f"versions.{f}", got.get(f) == v[f])
            tally("versions.clause", v["id"] in versions and got.get("clause") == v["clause"])
            kind("versions.clause", got.get("clause"), v["clause"], v["id"] in versions)
    fixes = {c["id"]: c for c in data["corrections"]}
    for c in gold["corrections"]:
        tally("corrections", fixes.get(c["id"]) == c)
    tally("question", data["question"] == gold["question"])
    extra = (len(set(events) - {e["id"] for e in gold["events"]})
             + len(set(versions) - {v["id"] for r in gold["rules"] for v in r["versions"]})
             + len(set(fixes) - {c["id"] for c in gold["corrections"]}))
    return {p: tuple(v) for p, v in out.items() if v[1]}, extra, errors


def predictions(cases, replies, mode):
    """{condition: (predictions by case id, per-case diagnostics)} for one mode's replies (retry
    conditions are scored by `run` from the retried replies)."""
    conds = [c for c in CONDITIONS[mode] if not c.endswith("_retry")]
    oracles = {"": lambda data, gold: data, "_oracle_anchor": oracle_anchor, "_oracle_clause": oracle_clause}
    out = {c: ({}, {}) for c in conds}
    for case in cases:
        reply, cid = replies[case["case_id"]], case["case_id"]
        obj = last_json(reply)
        if mode not in TRANSCRIBED:
            out[mode][0][cid] = answer(obj)
            out[mode][1][cid] = {"parsed": obj is not None}
            continue
        try:
            data = to_input(obj if obj is not None else {})
        except SchemaError as exc:
            for cond in conds:
                out[cond][1][cid] = {"parsed": obj is not None, "schema": str(exc)}
            continue
        parts, extra, errors = transcription(data, case["input"])
        for cond in conds:
            used = oracles[cond[len(mode):]](data, case["input"])
            # the transcription is kept: it is the natural-language track's predicted structure (src/sook/ctd)
            info = {"parsed": True, "parts": parts, "extra": extra, "errors": errors, "transcription": used}
            try:
                out[cond][0][cid] = execute(used)
            except Exception as exc:  # noqa: BLE001  a transcription can break the resolver in many ways
                info["execute"] = f"{type(exc).__name__}: {exc}"
            out[cond][1][cid] = info
    return out


def metrics(cases, preds, diagnostics):
    rows = score_all(cases, preds)
    status = lambda r: r["factors"].get("compound") and f"k{r['factors']['order']} {r['factors']['compound']}"  # noqa: E731
    result = {**summarize(rows), "by_level": by_factor(rows, "level"), "by_order": by_factor(rows, "order"),
              "by_order_compound": by_factor(rows, status),
              "unparsed": sum(not d.get("parsed") for d in diagnostics.values()),
              "schema_errors": sum("schema" in d for d in diagnostics.values()),
              "execute_errors": sum("execute" in d for d in diagnostics.values()),
              "schema_error_types": _types(d["schema"] for d in diagnostics.values() if "schema" in d),
              "execute_error_types": _types(d["execute"] for d in diagnostics.values() if "execute" in d)}
    parts = [d["parts"] for d in diagnostics.values() if "parts" in d]
    if parts:
        result["transcription"] = {p: _rate(sum(x[p][0] for x in parts if p in x), sum(x[p][1] for x in parts if p in x))
                                   for p in PARTS}
        result["transcription"]["case_exact"] = _rate(sum(all(h == t for h, t in x.values()) for x in parts), len(cases))
        result["transcription"]["extra_items"] = sum(d.get("extra", 0) for d in diagnostics.values())
        kinds = {}
        for d in diagnostics.values():
            for part, counts in d.get("errors", {}).items():
                for k, n in counts.items():
                    kinds.setdefault(part, {})[k] = kinds.get(part, {}).get(k, 0) + n
        result["transcription_errors"] = {p: dict(sorted(v.items(), key=lambda kv: -kv[1])) for p, v in kinds.items()}
    return rows, result


def _types(messages):
    """{error type: count}: the exception name and the message up to its first quoted value or colon."""
    out = {}
    for m in messages:
        name, _, rest = m.partition(": ")
        head = rest.split("'")[0].split(":")[0].strip()[:60]
        key = f"{name}: {head}" if head else name
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _rate(hits, n):
    return {"hits": hits, "n": n, "rate": hits / n if n else None}


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def schema_view(data, fact_names=None):
    """The EXTRACT-schema object of a resolver input (a perfect transcription), facts named by `fact_names`."""
    name = lambda k: (fact_names or {}).get(k, k)  # noqa: E731
    kinds, fields = {v: k for k, v in KINDS.items()}, {v: k for k, v in FIELDS.items()}
    clause = lambda c: c and ({"id": c["id"], "type": c["type"], "events": c["events"],  # noqa: E731
                               **{k: c[k] for k in ("op", "min") if k in c}} if c["type"] == "transitional"
                              else {"id": c["id"], "type": c["type"], "rule": c["rule"]})
    return {"facts": {"requested_amount": data["facts"]["base"],
                      **{name(k): v for k, v in data["facts"].items() if k != "base"}},
            "events": [{"id": e["id"], "date": e["date"], "recorded": e["recorded"]} for e in data["events"]],
            "rules": [{"id": r["id"], "kind": kinds[r["kind"]], "fact": r["fact"] and name(r["fact"]),
                       "anchor": r["anchor"], "lenity": r["lenity"],
                       "versions": [{"id": v["id"], "promulgated": v["promulgated"], "effective": v["effective_from"],
                                     "value": v["value"], "clause": clause(v["clause"])} for v in r["versions"]]}
                      for r in data["rules"]],
            "corrections": [{**c, "field": fields[c["field"]]} for c in data["corrections"]],
            "question": {"cutoff": data["question"]["known_at"],
                         **{k: data["question"][k] for k in ("rules", "decisions", "corrections")}}}


def glossary(lang, clauses_only=False):
    """Lines of the neutral phrasebook, each with the JSON part it becomes (built from the templates)."""
    t, w, book = TEMPLATES[lang, "neutral"], WORDS[lang], "neutral"
    line = lambda key, **kw: t[key].strip().format(**kw)  # noqa: E731
    ev, attr = w["event"], FACT_NAMES[lang, book]["score"]
    items = t["sep"].join(t["item"].format(name=ev, id=e) for e in ("E1", "E2", "E4"))
    tr = '"clause": {"id": "X1", "type": "transitional", "events": ["E1", "E2", "E4"], '
    rows = [
        (line("lenity", id="X2", event="E3", name=ev), '"lenity": {"id": "X2", "event": "E3"}'),
        (line("transitional", id="X1", events=items), tr + '"op": "all"}'),
        (line("tr_any", id="X1", events=items), tr + '"op": "any"}'),
        (line("tr_at_least", id="X1", events=items, min=2), tr + '"op": "at_least", "min": 2}'),
        (line("tr_none", id="X1", events=items), tr + '"op": "none"}'),
        (line("exemption", id="X3", rule_id="R1"), '"clause": {"id": "X3", "type": "exemption", "rule": "R1"}'),
    ]
    if not clauses_only:
        rows = [
            (line("fact", fact=attr, value="71"), f'"facts": {{"{attr}": 71}}'),
            (line("fact", fact=FACT_NAMES[lang, book]["base"], value=show_value(5200, "money", lang, book)),
             '"facts": {"requested_amount": 5200}'),
            (line("event_missing", id="E2", name=ev, recorded="2031-03-10"),
             '{"id": "E2", "date": null, "recorded": "2031-03-10"}'),
            (line("rule", id="R1", title=RULE_NAMES[lang, book]["score"], anchor="E1", anchor_name=ev),
             f'{{"id": "R1", "kind": "threshold", "fact": "{attr}", "anchor": "E1"}}'),
            (line("rule", id="R2", title=RULE_NAMES[lang, book]["penalty"], anchor="E4", anchor_name=ev),
             '{"id": "R2", "kind": "clawback", "fact": null, "anchor": "E4"}'),
            (line("version", id="R1.v2", start="2031-02-01", promulgated="2031-01-15", value="75"),
             '{"id": "R1.v2", "promulgated": "2031-01-15", "effective": "2031-02-01", "value": 75}'),
            *rows,
            (line("fix_date", id="C1", recorded="2031-09-05", target="E4", day="2031-06-25"),
             '{"id": "C1", "recorded": "2031-09-05", "target": "E4", "field": "date", "value": "2031-06-25"}'),
            (line("fix_start", id="C2", recorded="2031-09-06", target="R1.v2", day="2031-02-10"),
             '{"id": "C2", "recorded": "2031-09-06", "target": "R1.v2", "field": "effective", "value": "2031-02-10"}'),
            (line("fix_value", id="C3", recorded="2031-09-07", target="R2.v2", value=show_value(40, "percent", lang, book)),
             '{"id": "C3", "recorded": "2031-09-07", "target": "R2.v2", "field": "value", "value": 40}'),
            (line("ask_cut", known_at="2031-09-03"), '"cutoff": "2031-09-03"'),
            (line("ask_all"), '"cutoff": null'),
            (line("targets", rules="R1, R2", decisions="D1, D2", corrections=t["none"]),
             '"rules": ["R1", "R2"], "decisions": ["D1", "D2"], "corrections": []'),
        ]
    notes = [w["lenity_note"], w["clause_note"], w["copy_note"]]
    return "\n".join([w["head"], *(f"{a} -> {b}" for a, b in rows), *notes])


def guided_prompt(lang):
    """EXTRACT_NEUTRAL, the glossary and the worked example; the case text follows."""
    w, example = WORDS[lang], schema_view(EXAMPLE, FACT_NAMES[lang, "neutral"])
    return "\n\n".join([EXTRACT_NEUTRAL[lang], glossary(lang), w["example"] + "\n" + render(EXAMPLE, lang, "neutral"),
                        w["its_json"] + "\n" + json.dumps(example, ensure_ascii=False), w["now"]])


def clause_ids(obj):
    """'R1 (R1.v1, R1.v2); R2 (R2.v1)' from a first-pass transcription, or None if it lists no rule."""
    rules = obj.get("rules") if isinstance(obj, dict) else None
    parts = []
    for r in rules if isinstance(rules, list) else []:
        if isinstance(r, dict) and "id" in r:
            versions = [str(v["id"]) for v in r.get("versions") or [] if isinstance(v, dict) and "id" in v]
            parts.append(f"{r['id']} ({', '.join(versions)})")
    return "; ".join(parts) or None


def merge(first, second):
    """`first` (a transcription) with each rule's lenity clause and each version's clause taken from
    `second` (a clause pass: {rule id: {"lenity": ..., "clauses": {version id: ...}}}) where it gives one."""
    out = copy.deepcopy(first)
    if not isinstance(second, dict):
        return out
    for r in out.get("rules") if isinstance(out.get("rules"), list) else []:
        got = second.get(str(r.get("id"))) if isinstance(r, dict) else None
        if not isinstance(got, dict):
            continue
        if "lenity" in got:
            r["lenity"] = got["lenity"]
        clauses = got.get("clauses")
        for v in r.get("versions") or [] if isinstance(clauses, dict) else []:
            if isinstance(v, dict) and str(v.get("id")) in clauses:
                v["clause"] = clauses[str(v["id"])]
    return out


def failure(diagnostics, lang):
    """Why a transcription gave no prediction, for the retry prompt (None if it gave one)."""
    w = WORDS[lang]
    if not diagnostics.get("parsed"):
        return w["no_json"]
    if "schema" in diagnostics:
        return w["schema"].format(diagnostics["schema"])
    if "execute" in diagnostics:
        return w["execute"].format(diagnostics["execute"])
    return None


def prompt(case, mode, lang, ids=None):
    text, book = case["nl"][lang], case["nl"]["book"]
    if mode in ("guided", "clauses") and book != "neutral":
        raise ValueError(f"the {mode} prompt is written for the neutral phrasebook (release v2), not {book!r}")
    if mode in ("extract", "staged"):
        return (EXTRACT_NEUTRAL if book == "neutral" else EXTRACT)[lang] + "\n\n" + text
    if mode == "guided":
        return guided_prompt(lang) + "\n\n" + text
    if mode in SOLVE_TOKENS:
        view = json.dumps(schema_view(case["input"], FACT_NAMES[lang, book]), ensure_ascii=False)
        return instructions(lang, book) + "\n\n" + SOLVE[lang] + "\n" + view + (COT[lang] if mode == "solve_cot" else "")
    if mode == "clauses":
        return "\n".join([WORDS[lang]["clauses"], glossary(lang, clauses_only=True),
                          WORDS[lang]["ask"].format(ids=ids)]) + "\n\n" + text
    return instructions(lang, book) + "\n\n" + text + (COT[lang] if mode == "cot" else "")


class _Lazy:
    """The generator, loaded on first use (a run that only rescores cached replies loads no model)."""
    def __init__(self, args, config, generate):
        self.args, self.config, self.generate = args, config, generate

    def __call__(self, prompts, tokens, label):
        if self.generate is None:
            from sook.llm import Generator
            self.generate = Generator(self.args.model, self.args.revision, self.args.backend, self.args.max_model_len)
            self.config["model_commit"] = self.generate.commit
        with progress(len(prompts), label, "case") as bar:
            return self.generate(prompts, tokens, bar=bar)


def _key(config, args, split, mode):
    """The cache key of a mode's first replies (unchanged for direct, cot and extract)."""
    fields = {k: config[k] for k in ("model", "revision", "lang", "prompts")}
    if mode not in CONDITIONS or mode in ("guided", "staged"):
        fields["prompts_v2"] = config["prompts_v2"]
    if mode in SOLVE_TOKENS:
        fields["prompts_v3"] = config["prompts_v3"]
    return _sha(json.dumps(fields | {"split": split, "mode": mode, "max_model_len": args.max_model_len}, sort_keys=True))


def _replies(args, folder, split, prompts, keys, tokens, generate):
    """{case id: reply} for `prompts` ({case id: prompt}): replies cached under --output (or, read-only,
    under a --reuse run, then copied to --output) with the case's key; the rest generated and appended."""
    store = args.output / folder / split / "replies.jsonl"
    found, kept = {}, set()
    for root in [*args.reuse, args.output]:  # --output wins; within a file the last line wins
        path = root / folder / split / "replies.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if r.get("case_id") in prompts and r.get("key") == keys[r["case_id"]]:
                    found[r["case_id"]] = r["reply"]
                    if root == args.output:
                        kept.add(r["case_id"])
    todo = [cid for cid in prompts if cid not in found]
    texts = generate([prompts[cid] for cid in todo], tokens, f"{folder}/{split}") if todo else []
    new = [(cid, found[cid]) for cid in prompts if cid in found and cid not in kept] + list(zip(todo, texts, strict=True))
    if new:
        store.parent.mkdir(parents=True, exist_ok=True)
        with store.open("a", encoding="utf-8") as out:
            for cid, text in new:
                found[cid] = text
                out.write(json.dumps({"key": keys[cid], "case_id": cid, "reply": text}, ensure_ascii=False) + "\n")
    return found


def _first(args, config, cases, split, mode, generate):
    """{case id: reply} of a mode's first pass; staged: the extract reply with the clause pass merged in."""
    lang = args.lang
    if mode != "staged":
        prompts = {c["case_id"]: prompt(c, mode, lang) for c in cases}
        key = _key(config, args, split, mode)
        keys = {cid: key if mode in TOKENS else _sha(key + p) for cid, p in prompts.items()}
        budget = TOKENS.get(mode) or MORE_TOKENS.get(mode) or SOLVE_TOKENS[mode]
        return _replies(args, mode, split, prompts, keys, budget, generate)
    first = _first(args, config, cases, split, "extract", generate)
    ids = {c["case_id"]: clause_ids(last_json(first[c["case_id"]])) for c in cases}
    prompts = {c["case_id"]: prompt(c, "clauses", lang, ids[c["case_id"]]) for c in cases if ids[c["case_id"]]}
    key = _key(config, args, split, "staged")
    second = _replies(args, "staged", split, prompts, {cid: _sha(key + p) for cid, p in prompts.items()},
                      MORE_TOKENS["clauses"], generate)
    return {cid: json.dumps(merge(last_json(text), last_json(second[cid])), ensure_ascii=False) if cid in second else text
            for cid, text in first.items()}


def _retry(args, config, cases, split, mode, replies, diagnostics, generate):
    """(replies with the failed transcriptions asked for once more, the retried case ids)."""
    base = "guided" if mode == "guided" else "extract"
    prompts = {}
    for c in cases:
        why = failure(diagnostics[c["case_id"]], args.lang)
        if why is not None:
            obj = last_json(replies[c["case_id"]])
            previous = json.dumps(obj, ensure_ascii=False) if obj is not None else replies[c["case_id"]][-3000:] or "-"
            prompts[c["case_id"]] = WORDS[args.lang]["retry"].format(prompt=prompt(c, base, args.lang),
                                                                     previous=previous, error=why)
    key = _key(config, args, split, f"{mode}_retry")
    again = _replies(args, f"{mode}_retry", split, prompts, {cid: _sha(key + p) for cid, p in prompts.items()},
                     MORE_TOKENS["retry"], generate)
    return {**replies, **again}, set(prompts)


def run(args, generate=None):
    manifest = args.data / "manifest.json"
    config = {"model": args.model, "revision": args.revision, "lang": args.lang, "splits": args.splits,
              "limit": args.limit, "repo_commit": repo_commit(),
              "data_manifest": hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None,
              "prompts": _sha(json.dumps([INSTRUCTIONS[args.lang], INSTRUCTIONS_NEUTRAL[args.lang], COT[args.lang],
                                          EXTRACT[args.lang], EXTRACT_NEUTRAL[args.lang], TOKENS])),
              "scorer": "jtd-joint-v1"}
    if any(m in ("guided", "staged") for m in args.modes):  # only then, so the original runs keep their ids
        config["prompts_v2"] = _sha(json.dumps([guided_prompt(args.lang), glossary(args.lang, clauses_only=True),
                                                WORDS[args.lang], MORE_TOKENS], ensure_ascii=False))
    if any(m in SOLVE_TOKENS for m in args.modes):  # likewise: only runs with the oracle-reading modes get it
        config["prompts_v3"] = _sha(json.dumps([SOLVE[args.lang], SOLVE_TOKENS], ensure_ascii=False))
    args.output.mkdir(parents=True, exist_ok=True)
    generate = _Lazy(args, config, generate)
    for split in args.splits:
        with (args.data / f"{split}.jsonl").open(encoding="utf-8") as src:
            cases = [json.loads(line) for line in src if line.strip()][:args.limit]
        for mode in args.modes:
            replies = _first(args, config, cases, split, mode, generate)
            scored = predictions(cases, replies, mode)
            extra = {}
            if f"{mode}_retry" in CONDITIONS[mode]:
                retried, asked = _retry(args, config, cases, split, mode, replies, scored[mode][1], generate)
                preds, diag = predictions(cases, retried, mode)[mode]
                for cid in asked:
                    diag[cid]["retried"] = True
                scored[f"{mode}_retry"] = (preds, diag)
                extra[f"{mode}_retry"] = {"retry": {"asked": len(asked), "executed": sum(cid in preds for cid in asked)}}
            for cond in CONDITIONS[mode]:
                _write(args, config, cases, split, cond, *scored[cond], extra.get(cond, {}))
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def _write(args, config, cases, split, cond, preds, diag, extra):
    """predictions.jsonl and metrics.json of one condition and split, and its W&B run."""
    rows, result = metrics(cases, preds, diag)
    folder = args.output / cond / split
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "predictions.jsonl").open("w", encoding="utf-8") as out:
        for c, row in zip(cases, rows, strict=True):
            out.write(json.dumps({**row, "prediction": preds.get(c["case_id"]),
                                  "diagnostics": diag.get(c["case_id"])}, ensure_ascii=False) + "\n")
    result = {"condition": cond, "split": split, "config": config, **result, **extra}
    (folder / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{cond}/{split}: joint {result['joint']['rate']:.3f}, JVA {result['jva']['rate']:.3f}, "
          f"unparsed {result['unparsed']}, schema {result['schema_errors']}, execute {result['execute_errors']}",
          flush=True)
    run_id = f"jtd-{cond}-{split}-" + _sha(json.dumps({**config, "split": split, "condition": cond}, sort_keys=True))
    with tracking(f"jtd/{cond}/{split}", folder, {**config, "split": split, "condition": cond},
                  group=f"jtd-{args.model.split('/')[-1]}", job_type=cond, id=run_id, resume="allow") as wb:
        if wb is not None:
            wb.summary.update({"joint": result["joint"]["rate"], "jva": result["jva"]["rate"],
                               "decision": result["decision_accuracy"]["rate"],
                               **{f"level/{k}": v["rate"] for k, v in result["by_level"].items()},
                               **{f"order/{k}": v["rate"] for k, v in result["by_order"].items()}})


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/processed/jtd"))
    parser.add_argument("--splits", nargs="+", default=["test_iid", "test_heldout"])
    parser.add_argument("--modes", nargs="+", choices=list(CONDITIONS), default=["direct", "extract"])
    parser.add_argument("--lang", choices=("en", "ko"), default="en")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--revision")
    parser.add_argument("--backend", choices=("auto", "vllm", "hf"), default="auto")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reuse", type=Path, nargs="*", default=[],
                        help="earlier run folders whose cached replies are reused (read-only)")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse())

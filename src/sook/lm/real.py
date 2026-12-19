"""SOOK-Real (docs/46) in the lm format: real statute versions (`rs`) and real appeal chains (`ra`).

  python -m sook.lm.real                                    # data/processed/lm-real and data/processed/lm-mix
  python -m sook.lm.real --size 8000 --no-mix

A real case has one output, written in the answer schema of SOOK-JTD so that every objective, the scorer
and the 2x2 summary run unchanged: {"versions": {"A": "v1"}, "decisions": {}} (statute: the version that
applies; appeal: "stands" or "set_aside"). Training sets of the three data conditions have the same number
of examples: `lm` (synthetic, built by sook.lm.data), `lm-real` (real only) and `lm-mix` (half of each).
The test splits rs-test and ra-test are the whole SOOK-Real test sets and are written to both folders.

A case as known at its cutoff (scope, then answer; docs/44) is the same text without the late records,
re-rendered here exactly as scripts/build_real_statute.py and scripts/build_real_appeal.py render it
(tests/test_real_lm.py compares the two on every case that is present).
"""
import argparse
from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path
from random import Random
import re

FIELD = "A"
KINDS = {"rs": "statute", "ra": "appeal", "rc": "cited", "rf": "facts", "rj": "joint", "rt": "tenure", "rk": "koleg",
         "ms": "multi_statute", "mt": "multi_tenure", "rr": "role", "rl": "long"}
V0 = ("rs", "ra")  # SOOK-Real v0 (docs/46)
V1 = V0 + ("rc", "rf")  # + courts' version citations (docs/48)
V2 = V1 + ("rj", "rt")  # + several citations per judgment, and TimeQA facts (docs/49)
V3 = V2 + ("ms", "mt")  # + four questions over one file's records (docs/50)
BASES = {"v0": V0, "v1": V1, "v2": V2, "v3": V3}
EVAL_ONLY = ("rk",)  # KoLEG provisions: a test set only
CELLS = ("C00", "C01", "C10", "C11")
QUERY_APPEAL = "질의 시점 기준으로 원심판결(R1)은 유지되는가?"
HEAD = {
    "statute": ("You are given one article of a Korean statute and its recorded versions (v1, v2, ...), each with "
                "its promulgation date (공포) and its effective date (시행). The version that applies on a date is the "
                "latest one in force on that date among the records the query may use. If the query says to use only "
                "records promulgated by a cutoff date, versions promulgated after that date do not exist for it."),
    "appeal": ("You are given court rulings in one Korean case. R1 is the lower-court ruling under appeal. R2, when "
               "present, is the Supreme Court's ruling on that appeal, with its disposition (주문). R1 is set aside "
               "if a ruling the query may use reverses it (파기); otherwise it stands. If the query says to use only "
               "rulings pronounced by a cutoff date, later rulings do not exist for it."),
    "cited": ("You are given one article of a Korean statute with its recorded versions (v1, v2, ...), each with its "
              "promulgation date (공포) and its effective date (시행), and the way a court judgment cites that article "
              "(인용). A plain citation denotes the latest version recorded. A citation marked as superseded, of the "
              "form '구 ...(<date> ... 제<number>호로 개정되기 전의 것)', denotes the article as it stood immediately "
              "before the amendment promulgated on that date: versions promulgated on or after that date do not "
              "exist for it."),
    "facts": ("You are given one article of a Korean statute with its recorded versions (v1, v2, ...), each with its "
              "promulgation date (공포) and its effective date (시행), and a court judgment. When the file gives no "
              "account of the case, the latest version recorded applies. When it gives one (사건 내용), the version "
              "that applies is the one in force when the decisive act, disposition or event of the case took place: "
              "versions that took effect later do not exist for it."),
    "joint": ("You are given several articles of Korean statutes (A, B, ...), each with its recorded versions (A1, A2, "
              "...) with their promulgation (공포) and effective (시행) dates, and the way one court judgment cites each "
              "article (인용). Each citation is read on its own. A plain citation denotes the latest version recorded "
              "for its article. A citation marked as superseded, of the form '구 ...(<date> ... 제<number>호로 개정되기 "
              "전의 것)', denotes its article as it stood immediately before the amendment promulgated on that date: "
              "for that article only, versions promulgated on or after that date do not exist."),
    "tenure": ("You are given a subject, a relation and dated records of that relation (F1, F2, ...). Each record "
               "states what held from its start on, until the next record starts. The record that applies at a time "
               "is the latest one that starts at or before it, among the records the query may use. If the query "
               "says to use only records that start by a cutoff, records that start later do not exist for it."),
    "koleg": ("You are given one provision of a Korean statute and its recorded versions (v1, v2, ...), each with the "
              "date it took effect (시행). The version that applies on a date is the latest one in force on that date "
              "among the records the query may use. If the query says to use only records in force by a cutoff date, "
              "versions that took effect after that date do not exist for it."),
}
ANSWER = {
    "statute": 'Answer with one JSON object naming the version that applies: {"versions": {"A": "v1"}, "decisions": {}}.',
    "appeal": ('Answer with one JSON object, "stands" or "set_aside": '
               '{"versions": {"A": "stands"}, "decisions": {}}.'),
}
ANSWER["cited"] = ANSWER["facts"] = ANSWER["koleg"] = ANSWER["statute"]
ANSWER["joint"] = ('Answer with one JSON object naming the version each citation denotes: '
                   '{"versions": {"A": "A1", "B": "B2"}, "decisions": {}}.')
ANSWER["tenure"] = 'Answer with one JSON object naming the record that applies: {"versions": {"A": "F1"}, "decisions": {}}.'
# multi: the same records as statute and tenure, with four questions (A now, B then, C count, D previous)
HEAD["multi_statute"] = (
    "You are given one article of a Korean statute and its recorded versions (v1, v2, ...), each with its "
    "promulgation date (공포) and its effective date (시행), and questions (A, B, ...) about them. The version that "
    "applies on a date is the latest one in force on that date among the records the file may use. If the file says "
    "to use only records promulgated by a cutoff date, versions promulgated after that date do not exist for any of "
    "the questions.")
HEAD["multi_tenure"] = (
    "You are given a subject, a relation, dated records of that relation (F1, F2, ...) and questions (A, B, ...) "
    "about them. Each record states what held from its start on, until the next record starts. The record that "
    "applies at a time is the latest one that starts at or before it, among the records the file may use. If the "
    "file says to use only records that start by a cutoff, records that start later do not exist for any of the "
    "questions.")
# role (docs/52): a statute article whose cutoff names either date of a record; built in twin families that differ
# in that word only (scripts/build_real_probes.py)
HEAD["role"] = (
    "You are given one article of a Korean statute and its recorded versions (v1, v2, ...), each with its "
    "promulgation date (공포) and its effective date (시행). The version that applies on a date is the latest one in "
    "force on that date among the records the query may use. If the query says to use only records promulgated "
    "(공포) by a cutoff date, versions promulgated after that date do not exist for it. If it says to use only "
    "records in force (시행) by a cutoff date, versions that took effect after that date do not exist for it.")
ANSWER["role"] = ANSWER["statute"]
# long (docs/52): many articles of one statute in a file; one is asked about, the cutoff holds for every record
HEAD["long"] = (
    "You are given several articles of a Korean statute (A, B, ...), each with its recorded versions (A1, A2, ...) "
    "with their promulgation (공포) and effective (시행) dates, and a question about one of the articles. The version "
    "that applies on a date is the latest one of that article in force on that date among the records the query may "
    "use. If the query says to use only records promulgated by a cutoff date, versions of any article promulgated "
    "after that date do not exist for it.")
ANSWER["long"] = ('Answer with one JSON object naming the version that applies to the article asked about: '
                  '{"versions": {"A": "C1"}, "decisions": {}}.')
for _k, _ids in (("multi_statute", ("v2", "v1")), ("multi_tenure", ("F2", "F1"))):
    ANSWER[_k] = ('Answer every question in one JSON object: a record by its id, a count by its number, and "none" '
                  f'where there is no such record: {{"versions": {{"A": "{_ids[0]}", "B": "{_ids[1]}", "C": "2", '
                  f'"D": "{_ids[1]}"}}, "decisions": {{}}}}.')
# The example ids are the kind's own: a first version of this instruction showed "v2" for both kinds, and a model
# trained on synthetic cases copied it into every appeal answer (docs/47 section 7).
SCOPE = ('Scope: do not answer yet, and do not name the version or ruling that applies. List only the ids of the '
         'records the query may not use because of its cutoff: those {dated} after the cutoff date. Records dated '
         'on or before the cutoff are not listed. If the query gives no cutoff, or no record is after it, the list '
         'is empty.\nAnswer with one JSON object holding ids as written in the file: {example} or {{"late": []}}.')
SCOPE_WORDS = {"statute": dict(dated="promulgated (공포)", example='{"late": ["v3"]}'),
               "appeal": dict(dated="pronounced (선고)", example='{"late": ["R2"]}'),
               "tenure": dict(dated="that start", example='{"late": ["F3"]}'),
               "koleg": dict(dated="that took effect (시행)", example='{"late": ["v3"]}')}
SCOPE_WORDS |= {"multi_statute": SCOPE_WORDS["statute"], "multi_tenure": SCOPE_WORDS["tenure"],
                "long": dict(dated="promulgated (공포)", example='{"late": ["B3", "D2"]}'),
                "role": dict(dated="promulgated (공포) or put in force (시행), whichever date the query names,",
                             example='{"late": ["v3"]}')}
# v1 kinds: the constraint is not a stated date, so each has its own wording (the v0 wording above is frozen: runs
# trained on it exist)
SCOPE_V1 = {
    "cited": ('Scope: do not answer yet, and do not name the version the citation denotes. List only the ids of the '
              'records the citation excludes: when it is marked as superseded, those promulgated (공포) on or after '
              'the date of the amendment it names. Records promulgated before that date are not listed. If the '
              'citation is plain, or no record falls on or after that date, the list is empty.'),
    "facts": ('Scope: do not answer yet, and do not name the version that applies. List only the ids of the records '
              'the case excludes: those that took effect (시행) after the decisive act, disposition or event of the '
              'case. Records in force by then are not listed. If the file gives no account of the case, or no record '
              'took effect later, the list is empty.'),
    "joint": ('Scope: do not answer yet, and do not name the versions the citations denote. List only the ids of the '
              'records a citation excludes: for each article whose citation is marked as superseded, its versions '
              'promulgated (공포) on or after the date of the amendment that citation names. Versions of an article '
              'with a plain citation are never listed. If no record is excluded, the list is empty.'),
}
SCOPE_TAIL = '\nAnswer with one JSON object holding ids as written in the file: {"late": ["v3"]} or {"late": []}.'
SCOPE_TAILS = {"joint": SCOPE_TAIL.replace('"v3"', '"A3"')}  # an example id of the kind's own
# Scope as a rule (docs/52): the model states the limit the constraint sets, and a program compares it with the
# dates of the records. BY: per kind, the record dates a rule may name and the field that holds each. A kind that
# is not here (facts: the date has to be inferred from the account of the case) keeps the list.
_LAW = {"promulgated": "promulgated", "effective": "effective"}
BY = {"statute": _LAW, "multi_statute": _LAW, "cited": _LAW, "joint": _LAW, "role": _LAW, "long": _LAW,
      "appeal": {"pronounced": "date"}, "tenure": {"start": "start"}, "multi_tenure": {"start": "start"},
      "koleg": {"effective": "start"}}
RULE = ('Scope: do not answer yet, and do not name the record that applies. State the limit that {source} sets on the '
        'records that may be used, as one JSON object. "until" is the limit date, written as {form}. "by" names the '
        'date of a record that is compared with it: {bys}. "through" is true when a record dated on the limit date '
        'itself may be used, and false when only records dated before it may. If {source} sets no limit, "until" is '
        'null.\nAnswer with one JSON object: {example} or {{"until": null}}.')
_LAW_BYS = '"promulgated" (공포) or "effective" (시행)'
RULE_WORDS = {
    "statute": dict(source="the query", form="YYYY-MM-DD", bys=_LAW_BYS,
                    example='{"until": "2015-03-27", "by": "promulgated", "through": true}'),
    "appeal": dict(source="the query", form="YYYY-MM-DD", bys='"pronounced" (선고)',
                   example='{"until": "2019-05-30", "by": "pronounced", "through": true}'),
    "tenure": dict(source="the query", form="YYYY", bys='"start"',
                   example='{"until": "1987", "by": "start", "through": true}'),
    "koleg": dict(source="the query", form="YYYY-MM-DD", bys='"effective" (시행)',
                  example='{"until": "2015-03-27", "by": "effective", "through": true}'),
    "cited": dict(source="the citation", form="YYYY-MM-DD", bys=_LAW_BYS,
                  example='{"until": "2007-12-21", "by": "promulgated", "through": false}'),
}
RULE_WORDS |= {"role": RULE_WORDS["statute"], "long": RULE_WORDS["statute"], "multi_statute": RULE_WORDS["statute"] | {"source": "the file"},
               "multi_tenure": RULE_WORDS["tenure"] | {"source": "the file"}}
RULE_JOINT = ('Scope: do not answer yet, and do not name the versions the citations denote. For each article, state the '
              'limit its citation sets on the records of that article, as one JSON object with one entry per article. '
              '"until" is the limit date, written as YYYY-MM-DD. "by" names the date of a record that is compared with '
              f'it: {_LAW_BYS}. "through" is true when a record dated on the limit date itself may be used, and false '
              'when only records dated before it may. For an article whose citation sets no limit, "until" is null.\n'
              'Answer with one JSON object: {"A": {"until": "2007-12-21", "by": "promulgated", "through": false}, '
              '"B": {"until": null}}.')


def real_split(split):
    """Whether an lm split name is a SOOK-Real test or dev split (rs-test, rc-dev, ...)."""
    return split[:2] in KINDS and split[2:3] == "-"


def is_real(data):
    return "late_records" in data and "records" in data


def kind(data):
    return data.get("task") or ("statute" if "article" in data else "appeal")


def instruction(data):
    return HEAD[kind(data)] + "\n" + ANSWER[kind(data)]


def scope_instruction(data, style="list"):
    k = kind(data)
    if style == "rule" and k in BY:
        return HEAD[k] + "\n" + (RULE_JOINT if k == "joint" else RULE.format(**RULE_WORDS[k]))
    return HEAD[k] + "\n" + (SCOPE_V1[k] + SCOPE_TAILS.get(k, SCOPE_TAIL) if k in SCOPE_V1 else SCOPE.format(**SCOPE_WORDS[k]))


def _kdate(iso):
    d = date.fromisoformat(iso)
    return f"{d.year}. {d.month}. {d.day}."


def text(data, records=None, cutoff=False):
    """The case text over `records` (default: all) and `cutoff` (default: the case's own; None for no line)."""
    records = data["records"] if records is None else records
    cutoff = data["cutoff"] if cutoff is False else cutoff
    if kind(data) == "joint":  # one block per article; only the marked articles carry the court's words
        lines = [f"판결: {data['court']} {data['judged']} 선고"]
        for a in data["articles"]:
            lines += [f"[{a['field']}] 조문: {a['article']}", "기록:"]
            lines += [f"{r['id']}: 공포 {r['promulgated']}, 시행 {r['effective']}: {r['text']}"
                      for r in records if r["field"] == a["field"]]
            lines.append(f"인용: {a['citation'] if cutoff is not None and a['marked'] else a['article']}")
        lines.append("각 인용이 가리키는 판본은?")
        return "\n".join(lines)
    if kind(data) == "long":
        lines = []
        for a in data["articles"]:
            lines += [f"[{a['field']}] 조문: {a['article']}", "기록:"]
            lines += [f"{r['id']}: 공포 {r['promulgated']}, 시행 {r['effective']}: {r['text']}"
                      for r in records if r["field"] == a["field"]]
        lines.append(f"{data['target']}에 [{data['asked']}] 조문에 적용되는 판본은?")
        if cutoff:
            lines.append(f"{cutoff}까지 공포된 기록만 사용한다.")
        return "\n".join(lines)
    if kind(data) == "multi_statute":
        lines = [f"조문: {data['article']}", "기록:"]
        lines += [f"{r['id']}: 공포 {r['promulgated']}, 시행 {r['effective']}: {r['text']}" for r in records]
        lines += ["질문:", f"A. {data['target']}에 적용되는 판본은?", f"B. {data['then']}에 적용되던 판본은?",
                  f"C. {data['target']}까지 시행된 판본은 몇 개인가?", "D. A의 판본 바로 앞에 적용되던 판본은?"]
        if cutoff:
            lines.append(f"{cutoff}까지 공포된 기록만 사용한다.")
        return "\n".join(lines)
    if kind(data) == "multi_tenure":
        lines = [f"Subject: {data['subject']}", f"Relation: {data['relation']}", "Records:"]
        lines += [f"{r['id']}: from {r['label']}: {r['text']}" for r in records]
        lines += ["Questions:", f"A. Which record applies in {data['target']}?", f"B. Which record applied in {data['then']}?",
                  f"C. How many records had started by {data['target']}?",
                  "D. Which record applied immediately before the one in A?"]
        if cutoff is not None:
            lines.append(f"Use only records that start in or before {cutoff}.")
        return "\n".join(lines)
    if kind(data) == "tenure":
        lines = [f"Subject: {data['subject']}", f"Relation: {data['relation']}", "Records:"]
        lines += [f"{r['id']}: from {r['label']}: {r['text']}" for r in records]
        lines.append(data["question"])
        if cutoff is not None:
            lines.append(f"Use only records that start in or before {cutoff}.")
        return "\n".join(lines)
    if kind(data) == "koleg":
        lines = [f"조문: {data['article']}", "기록:"]
        lines += [f"{r['id']}: 시행 {r['start']}: {r['text']}" for r in records]
        lines.append(f"{data['target']}에 적용되는 판본은?")
        if cutoff is not None:
            lines.append(f"{cutoff}까지 시행된 기록만 사용한다.")
        return "\n".join(lines)
    if kind(data) in ("cited", "facts"):
        lines = [f"조문: {data['article']}", "기록:"]
        lines += [f"{r['id']}: 공포 {r['promulgated']}, 시행 {r['effective']}: {r['text']}" for r in records]
        lines.append(f"판결: {data['court']} {data['judged']} 선고")
        if kind(data) == "cited":  # the court's own words when the constraint holds, else the bare article name
            lines.append(f"인용: {data['citation'] if cutoff is not None else data['article']}")
            lines.append("이 인용이 가리키는 판본은?")
        else:
            if cutoff is not None:
                lines.append(f"사건 내용: {data['facts']}")
            lines.append("이 판결에서 이 조문에 적용되는 판본은?")
        return "\n".join(lines)
    if kind(data) in ("statute", "role"):
        lines = [f"조문: {data['article']}", "기록:"]
        lines += [f"{r['id']}: 공포 {r['promulgated']}, 시행 {r['effective']}: {r['text']}" for r in records]
        lines.append(f"{data['target']}에 적용되는 판본은?")
        if cutoff:
            lines.append(f"{cutoff}까지 {'시행' if data.get('basis') == 'effective' else '공포'}된 기록만 사용한다.")
        return "\n".join(lines)
    lines = [f"{r['id']}: {r['text']}" for r in records]
    if data["case_name"]:
        lines.append(f"사건명: {data['case_name']}")
    if cutoff is not None:
        lines.append(f"{_kdate(cutoff)}까지 선고된 판결만 사용한다.")
    lines.append(QUERY_APPEAL)
    return "\n".join(lines)


def record_ids(data):
    return [r["id"] for r in data["records"]]


def late_records(data):
    """Ids of the records dated after the cutoff (promulgation for statutes, pronouncement for rulings)."""
    if data["cutoff"] is None:
        return []
    if kind(data) in ("cited", "facts", "joint"):  # the court fixed the version: every record after it is excluded
        return list(data["late_records"])
    when = {"statute": "promulgated", "multi_statute": "promulgated", "long": "promulgated", "appeal": "date"}.get(kind(data), "start")
    if kind(data) == "role":
        when = data["basis"]
    return [r["id"] for r in data["records"] if r[when] > data["cutoff"]]


def scope_rule(data):
    """The limit the case's constraint sets, as the scope step of style `rule` states it: {"until", "by",
    "through"} ({"until": None} without a constraint), one per article for the joint task; None for a kind whose
    limit is not a stated date."""
    k = kind(data)
    if k not in BY:
        return None
    if k == "joint":
        on = data["cutoff"] is not None
        return {a["field"]: {"until": a["cutoff"], "by": "promulgated", "through": False} if on and a["marked"]
                else {"until": None} for a in data["articles"]}
    if data["cutoff"] is None:
        return {"until": None}
    if k == "cited":  # as it stood before the amendment of that date
        return {"until": data["cutoff"], "by": "promulgated", "through": False}
    by = data.get("basis") or {"appeal": "pronounced", "koleg": "effective"}.get(k) or next(iter(BY[k]))
    return {"until": data["cutoff"], "by": by, "through": True}


def stamp(value):
    """(year[, month[, day]]) of a date written 2010-01-13, 2010. 1. 13. or 2010; None when it is not one."""
    nums = re.findall(r"\d+", value) if isinstance(value, str) else []
    if not nums or len(nums[0]) != 4 or len(nums) > 3:
        return None
    return tuple(int(n) for n in nums)


def read_rule(obj, data):
    """A reply's rule in the form of scope_rule, dates as stamps; None when it is not a rule for this kind."""
    k = kind(data)

    def one(r):
        if not isinstance(r, dict) or "until" not in r:
            return None
        if r["until"] is None:
            return {"until": None}
        until = stamp(r["until"])
        if until is None or r.get("by") not in BY[k] or not isinstance(r.get("through"), bool):
            return None
        return {"until": until, "by": r["by"], "through": r["through"]}

    if k not in BY or not isinstance(obj, dict):
        return None
    if k != "joint":
        return one(obj)
    rules = {a["field"]: one(obj.get(a["field"])) for a in data["articles"]}
    return None if any(r is None for r in rules.values()) else rules


def rule_late(data, rule):
    """Ids of the records a rule (as read_rule returns it) excludes. Dates are compared as far as both are
    written: a record of 1968 is not after a limit of 1968-06-01."""
    k = kind(data)

    def late(records, r):
        if r["until"] is None:
            return []
        out = []
        for rec in records:
            day = stamp(rec[BY[k][r["by"]]])
            n = min(len(day), len(r["until"]))
            if day[:n] > r["until"][:n] or (not r["through"] and day[:n] == r["until"][:n]):
                out.append(rec["id"])
        return out

    if k != "joint":
        return late(data["records"], rule)
    return [i for f, r in rule.items() for i in late([x for x in data["records"] if x["field"] == f], r)]


def same_rule(a, b):
    """Whether two rules of read_rule's form state the same limit."""
    if a is None or b is None:
        return False
    if "until" not in a:  # joint: one rule per article
        return a.keys() == b.keys() and all(same_rule(a[f], b[f]) for f in a)
    return a["until"] == b["until"] and (a["until"] is None or (a["by"], a["through"]) == (b["by"], b["through"]))


def view_prompt(data, late, keep_cutoff=False):
    """The answer prompt on the case without the records in `late`; None when nothing answerable is left."""
    late = set(late)
    records = [r for r in data["records"] if r["id"] not in late]
    if not records or (kind(data) == "appeal" and records[0]["id"] != "R1"):
        return None
    if kind(data) == "joint" and {r["field"] for r in records} != {a["field"] for a in data["articles"]}:
        return None  # an article lost every version
    return instruction(data) + "\n\n" + text(data, records, data["cutoff"] if keep_cutoff else None)


def scope_prompt(data, style="list"):
    return scope_instruction(data, style) + "\n\n" + data["text"]


def field(data):
    """The output id of a single-output case: A, but for the long task the label of the article asked about. Its
    answer example keys "A", which is also article [A]'s label, and models answer under the label asked (docs/53 §8)."""
    return data["asked"] if kind(data) == "long" else FIELD


def golds(data):
    """{output: gold value}; one output (field()) except for the joint task."""
    return dict(data["gold"]) if isinstance(data["gold"], dict) else {field(data): data["gold"]}


def leak_values(data):
    """{output: the answer if the late records were used}, for the outputs where that differs from the gold."""
    leak = data.get("leak_answer")
    if leak is None:
        return {}
    gold = golds(data)
    return {f: v for f, v in (leak if isinstance(leak, dict) else {field(data): leak}).items() if v is not None and v != gold[f]}


def leak_value(data):
    """The single-output form of leak_values; None when the gold is what the late records give."""
    return leak_values(data).get(field(data))


# --- lm examples ----------------------------------------------------------------------------------

def example(case, source):
    gold, leak = golds(case), leak_values(case)
    meta = {"kind": KINDS[source], "after_cutoff": bool(case["after_cutoff"]), **case.get("meta", {})}
    for k in ("shown_text_differs", "outcome_class", "field", "law", "remand_history"):
        if k in case:
            meta[k] = case[k]
    return {"id": f"{source}:{case['case_id']}", "case_id": case["case_id"], "family": f"{source}:{case['family_id']}",
            "source": source, "variant": case["variant"], "level": 0,
            "prompt": instruction(case) + "\n\n" + case["text"],
            "answer": {"versions": gold, "decisions": {}},
            "impact": {"cutoff": list(leak)} if leak else {}, "fields": list(gold),
            "labels": {f: [0, int(f in leak)] for f in gold}, "gold": gold,
            "negatives": [{"method": "ignore_cutoff", "outputs": {**gold, **leak}}] if leak else [],
            "factorial": {"after_cutoff": bool(case["after_cutoff"])}, "meta": meta}


def pairs_of(cases, source):
    by = {}
    for c in cases:
        by.setdefault(c["family_id"], {})[c["variant"]] = c
    out = []
    for fam, cells in by.items():
        if set(cells) != set(CELLS):
            continue
        for a, b, kind_ in (("C00", "C01", "R"), ("C10", "C11", "R"), ("C00", "C10", "T"), ("C01", "C11", "T")):
            ga, gb = golds(cells[a]), golds(cells[b])
            out.append({"a": f"{source}:{cells[a]['case_id']}", "b": f"{source}:{cells[b]['case_id']}", "kind": kind_,
                        "family": f"{source}:{fam}", "change": [f for f in ga if ga[f] != gb[f]],
                        "stay": [f for f in ga if ga[f] == gb[f]]})
    return out


def read(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_inputs(split, real):
    """{example id: real case} for an lm split name: rs-<split>, ra-<split>, or train / dev (both kinds)."""
    if real_split(split):
        parts = [(split[:2], split[3:])]
    else:
        parts = [(s, split) for s in KINDS]  # kinds that are not built here are skipped below
    out = {}
    for source, name in parts:
        path = Path(real) / KINDS[source] / f"{name}.jsonl"
        if path.exists():
            out.update({f"{source}:{c['case_id']}": c for c in read(path)})
    return out


def sample_families(cases, n, rng):
    """`cases` of `n` families drawn at random (all when there are fewer)."""
    fams = sorted({c["family_id"] for c in cases})
    keep = set(rng.sample(fams, min(n, len(fams))))
    return [c for c in cases if c["family_id"] in keep]


def split_rows(real, name, per_kind, rng, kinds=V0):
    """Examples and pairs of split `name` over `kinds`; `per_kind` families of each (None: all)."""
    examples, pairs = [], []
    for source, folder in ((k, KINDS[k]) for k in kinds):
        cases = read(Path(real) / folder / f"{name}.jsonl")
        if per_kind is not None:
            cases = sample_families(cases, per_kind, rng)
        pick = {f: rng.choice(CELLS) for f in sorted({c["family_id"] for c in cases})}
        for c in cases:
            ex = example(c, source)
            ex["one_per_family"] = c["variant"] == pick[c["family_id"]]
            examples.append(ex)
        pairs += pairs_of(cases, source)
    return examples, pairs


def write(output, stem, examples, pairs, manifest):
    for name, rows in ((stem, examples), (f"pairs-{stem}", pairs)):
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (output / f"{name}.jsonl").write_text(body, encoding="utf-8")
        manifest["files"][f"{name}.jsonl"] = hashlib.sha256(body.encode()).hexdigest()
    manifest["counts"][stem] = {"examples": len(examples), "pairs": len(pairs),
                                "pivotal": sum(bool(p["change"]) for p in pairs),
                                "sources": dict(Counter(e["source"] for e in examples))}
    print(output.name, stem, manifest["counts"][stem], flush=True)


def halve(examples, pairs, rng):
    """Half of the families of a synthetic split, with the pairs that stay whole."""
    fams = sorted({e["family"] for e in examples})
    keep = set(rng.sample(fams, len(fams) // 2))
    examples = [e for e in examples if e["family"] in keep]
    ids = {e["id"] for e in examples}
    return examples, [p for p in pairs if p["a"] in ids and p["b"] in ids]


def build(real, output, synth=None, mix=None, size=None, seed=911, kinds=V0, families=None, tests=()):
    """`output` (real only) and, with `synth` and `mix`, the half-and-half folder. `size`: training examples of
    each folder (default: as many as the synthetic training set, else 8,000); dev is a quarter of it.
    `kinds`: train on these kinds only (the test sets of both are always written). `families`: training
    families per kind instead of `size` (the low-data conditions); dev keeps a quarter as many, at least 25.
    `tests`: further kinds whose test set is written (the evaluation-only ones)."""
    synth_rows = {}
    if synth is not None:
        synth_rows = {s: (read(synth / f"{s}.jsonl"), read(synth / f"pairs-{s}.jsonl")) for s in ("train", "dev")}
        size = size or len(synth_rows["train"][0])
    size = size or 8000
    plans = [(output, 1.0)] + ([(mix, 0.5)] if mix is not None and synth is not None else [])
    for folder, share in plans:
        folder.mkdir(parents=True, exist_ok=True)
        manifest = {"files": {}, "counts": {}, "size": size, "real_share": share, "seed": seed}
        if tuple(kinds) != V0 or families is not None:  # the default folders keep their first manifest (and hash)
            manifest.update(kinds=list(kinds), families_per_kind=families)
        for name, total in (("train", size), ("dev", size // 4)):
            rng = Random(f"lm-real/{seed}/{name}/{share}")
            per_kind = max(1, round(total * share / (4 * len(kinds))))  # four cells per family
            if families is not None:
                per_kind = families if name == "train" else max(25, families // 4)
            examples, pairs = split_rows(real, name, per_kind, rng, kinds)
            if share < 1:
                more, more_pairs = halve(*synth_rows[name], rng)
                examples, pairs = more + examples, more_pairs + pairs
            write(folder, name, examples, pairs, manifest)
        for source in sorted(set(V0) | set(kinds) | set(tests), key=list(KINDS).index):  # v0 tests always
            if source in tests and not (Path(real) / KINDS[source] / "test.jsonl").exists():
                print(f"{folder.name}: no {KINDS[source]} test set under {real} (skipped)", flush=True)
                continue
            cases = read(Path(real) / KINDS[source] / "test.jsonl")
            write(folder, f"{source}-test", [example(c, source) for c in cases], pairs_of(cases, source), manifest)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


PROBES = ("stay", "cross", "shiftin", "shiftout")  # scripts/build_real_probes.py; plus the role and long test sets


def build_probes(real, output):
    """An lm folder of the evaluation-only probe splits found under `real` (docs/52): <kind>-<probe> for every
    probe file, rr-test and rl-test. Its own folder, so the training folders keep their manifests."""
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"files": {}, "counts": {}}
    for source, folder in KINDS.items():
        names = [n for n in PROBES if (Path(real) / folder / f"{n}.jsonl").exists()]
        names += ["test"] if source in ("rr", "rl") and (Path(real) / folder / "test.jsonl").exists() else []
        for name in names:
            cases = read(Path(real) / folder / f"{name}.jsonl")
            write(output, f"{source}-{name}", [example(c, source) for c in cases], pairs_of(cases, source), manifest)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


# --- the 2x2 summary of a real split ---------------------------------------------------------------

def fam_rows(examples, got):
    """Family rows in the form of evaluation.factorial.rows from {example id: {output: value}}. A cell is right
    when every output is; revise, preserve and leaked count outputs."""
    by = {}
    for e in examples:
        by.setdefault(e["family"], {})[e["variant"]] = e
    out = []
    for fam, cells in sorted(by.items()):
        if set(cells) != set(CELLS):
            continue
        gold = {k: e["gold"] for k, e in cells.items()}
        pred = {k: got.get(e["id"], {}) for k, e in cells.items()}
        # statute cases carry the family's flag on C11 only; appeal cases on every cell
        row = {"family": fam, "after": cells["C11"]["factorial"]["after_cutoff"], "level": 0,
               "meta": cells["C00"].get("meta", {}),
               # the leak effect E_C11 - E_C10 reads as leakage only where the two cells share the gold (not so in
               # joint files, whose other articles must still be applied in C11)
               "same_gold": gold["C10"] == gold["C11"]}
        for k in CELLS:
            row[k] = all(pred[k].get(f) == v for f, v in gold[k].items())
        for t in (0, 1):
            g0, g1, p1 = gold[f"C{t}0"], gold[f"C{t}1"], pred[f"C{t}1"]
            rev = [f for f in g1 if g1[f] != g0[f]]
            keep = [f for f in g1 if g1[f] == g0[f]]
            row[f"revise_T{t}"] = (sum(p1.get(f) == g1[f] for f in rev), len(rev))
            row[f"preserve_T{t}"] = (sum(p1.get(f) == g1[f] for f in keep), len(keep))
        leak = next((n["outputs"] for n in cells["C11"]["negatives"] if n["method"] == "ignore_cutoff"), {})
        diff = [f for f in leak if leak[f] != gold["C11"][f]]
        if row["after"] and diff:
            row["leaked"] = (sum(pred["C11"].get(f) == leak[f] for f in diff), len(diff))
        out.append(row)
    return out


def groups(rows):
    """Named subsets reported beside the whole split: reversed appeals, statutes whose two versions differ as shown,
    and for v1 the families with two or more excluded versions, those whose named amendment is not itself a record,
    and the facts tiers (how the dates of the excerpt sit against the gold version's window)."""
    out = {}
    if any(r["meta"].get("outcome_class") for r in rows):
        out["reversed"] = [r for r in rows if r["meta"].get("outcome_class") == "reversed"]
    if any("shown_text_differs" in r["meta"] for r in rows):
        out["text_differs"] = [r for r in rows if r["meta"].get("shown_text_differs")]
    if any("n_late" in r["meta"] for r in rows):  # v1: harder after-families, with every before-family kept beside them
        after = lambda r: r["meta"].get("placement") == "after"  # noqa: E731
        out["late_2plus"] = [r for r in rows if not after(r) or r["meta"]["n_late"] >= 2]
        if any("amendment_shown" in r["meta"] for r in rows):
            out["amendment_not_shown"] = [r for r in rows if not after(r) or not r["meta"]["amendment_shown"]]
    for t in ("all", "earliest", "some"):
        if any(r["meta"].get("facts_tier") == t for r in rows):
            out[f"tier_{t}"] = [r for r in rows if r["meta"].get("facts_tier") == t]
    if any(r["meta"].get("kind", "").startswith("multi") for r in rows):  # multi: longer histories
        out["records_4plus"] = [r for r in rows if r["meta"].get("n_records", 0) >= 4]
    for key in ("probe", "basis"):  # probes: per transformation; role: per date the cutoff names
        for v in sorted({r["meta"][key] for r in rows if key in r["meta"]}):
            out[f"{key}_{v}"] = [r for r in rows if r["meta"].get(key) == v]
    for n in sorted({r["meta"]["n_articles"] for r in rows if "n_articles" in r["meta"]}):  # long: by file size
        out[f"long_{n}"] = [r for r in rows if r["meta"].get("n_articles") == n]
    for law in sorted({r["meta"]["law"] for r in rows if r["meta"].get("law")}):  # few statutes carry a set
        out[f"law_{law}"] = [r for r in rows if r["meta"].get("law") == law]
    for n in (2, 3):  # joint: by the number of articles in the file
        if any(r["meta"].get("n_fields") == n for r in rows):
            out[f"articles_{n}"] = [r for r in rows if r["meta"].get("n_fields") == n]
    return out


def parse_variant(name):
    """(training kinds, kinds whose test set is written, training families per kind or None) of a variant name:
    a base (v0 .. v3, one kind code, or the older f<N> = v0 with N families per kind), then any of -no-<kind>
    (hold that kind out of training; its test set is still written), -with-<kind> (train on a further kind, e.g.
    v3-with-rr) and -f<N> (N training families per kind).
    v3-no-ms-no-mt: train on the six single-question kinds, test on all eight and KoLEG."""
    tokens = name.split("-")
    head, families = tokens.pop(0), None
    if head[:1] == "f" and head[1:].isdigit():
        base, families = V0, int(head[1:])
    elif head in BASES:
        base = BASES[head]
    elif head in KINDS and head not in EVAL_ONLY:
        base = (head,)
    else:
        raise SystemExit(f"unknown variant {name}: start with one of {', '.join(BASES)}, a kind code or f<N>")
    kinds = list(base)
    while tokens:
        t = tokens.pop(0)
        if t == "no" and tokens and tokens[0] in kinds and len(kinds) > 1:
            kinds.remove(tokens.pop(0))
        elif t == "with" and tokens and tokens[0] in KINDS and tokens[0] not in kinds + list(EVAL_ONLY):
            kinds.append(tokens.pop(0))
        elif t[:1] == "f" and t[1:].isdigit():
            families = int(t[1:])
        else:
            raise SystemExit(f"unknown variant {name}: after the base use -no-<kind of the base>, -with-<kind> or -f<N>")
    tests = tuple(base) + tuple(k for k in kinds if k not in base) + (EVAL_ONLY if head in ("v2", "v3") else ())
    return tuple(kinds), tests, families


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--real", type=Path, default=Path("data/processed/real"))
    p.add_argument("--synth", type=Path, default=Path("data/processed/lm"))
    p.add_argument("--output", type=Path, default=Path("data/processed/lm-real"))
    p.add_argument("--mix", type=Path, default=Path("data/processed/lm-mix"))
    p.add_argument("--no-mix", action="store_true")
    p.add_argument("--size", type=int, help="training examples per folder (default: the synthetic training set's)")
    p.add_argument("--probes", action="store_true", help="write the probe splits under --real to <output>-probes")
    p.add_argument("--variant", help="a real-only training variant, written to <output>-<variant>: v1 = rs ra rc rf; "
                                     "v2 = v1 + rj rt; v3 = v2 + ms mt; one kind code = that kind only; then "
                                     "-no-<kind> to hold a kind out and -f<N> for N training families per kind "
                                     "(v3-no-ms-no-mt, v3-f50)")
    args = p.parse_args(argv)
    if args.probes:
        return build_probes(args.real, args.output.with_name(f"{args.output.name}-probes"))
    synth = args.synth if (args.synth / "train.jsonl").exists() else None
    if args.variant:
        size = args.size or (sum(1 for _ in (synth / "train.jsonl").open(encoding="utf-8")) if synth else None)
        kinds, tests, families = parse_variant(args.variant)
        return build(args.real, args.output.with_name(f"{args.output.name}-{args.variant}"), size=size, kinds=kinds,
                     families=families, tests=tests)
    if synth is None and not args.no_mix:
        raise SystemExit(f"{args.synth} is missing: build it first (python -m sook.lm.data) or pass --no-mix")
    build(args.real, args.output, None if args.no_mix else synth, None if args.no_mix else args.mix, args.size)


if __name__ == "__main__":
    main()

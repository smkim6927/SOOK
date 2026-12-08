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

from benchmarks.joint_dependency.render import INSTRUCTIONS, INSTRUCTIONS_NEUTRAL, instructions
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
TOKENS = {"direct": 1024, "cot": 4096, "extract": 4096}
CONDITIONS = {"direct": ("direct",), "cot": ("cot",),
              "extract": ("extract", "extract_oracle_anchor", "extract_oracle_clause")}
KINDS = {"threshold": "gate", "rate": "rate", "cap": "cap", "clawback": "penalty"}
FIELDS = {"date": "date", "effective": "effective_from", "value": "value"}
PARTS = ("facts.base", "events.date", "events.recorded", "rules.kind", "rules.anchor", "rules.lenity", "rules.fact",
         "versions.promulgated", "versions.effective_from", "versions.value", "versions.clause", "corrections",
         "question")


class SchemaError(ValueError):
    pass


def last_json(text):
    """The last top-level JSON object in `text`, or None."""
    decoder, found, i = json.JSONDecoder(), None, text.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
        except ValueError:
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
    """{condition: (predictions by case id, per-case diagnostics)} for one mode's replies."""
    out = {c: ({}, {}) for c in CONDITIONS[mode]}
    for case in cases:
        reply, cid = replies[case["case_id"]], case["case_id"]
        obj = last_json(reply)
        if mode != "extract":
            out[mode][0][cid] = answer(obj)
            out[mode][1][cid] = {"parsed": obj is not None}
            continue
        try:
            data = to_input(obj if obj is not None else {})
        except SchemaError as exc:
            for cond in CONDITIONS[mode]:
                out[cond][1][cid] = {"parsed": obj is not None, "schema": str(exc)}
            continue
        parts, extra, errors = transcription(data, case["input"])
        for cond, used in (("extract", data), ("extract_oracle_anchor", oracle_anchor(data, case["input"])),
                           ("extract_oracle_clause", oracle_clause(data, case["input"]))):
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


def prompt(case, mode, lang):
    text, book = case["nl"][lang], case["nl"]["book"]
    if mode == "extract":
        return (EXTRACT_NEUTRAL if book == "neutral" else EXTRACT)[lang] + "\n\n" + text
    return instructions(lang, book) + "\n\n" + text + (COT[lang] if mode == "cot" else "")


def run(args, generate=None):
    manifest = args.data / "manifest.json"
    config = {"model": args.model, "revision": args.revision, "lang": args.lang, "splits": args.splits,
              "limit": args.limit, "repo_commit": repo_commit(),
              "data_manifest": hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None,
              "prompts": _sha(json.dumps([INSTRUCTIONS[args.lang], INSTRUCTIONS_NEUTRAL[args.lang], COT[args.lang],
                                          EXTRACT[args.lang], EXTRACT_NEUTRAL[args.lang], TOKENS])),
              "scorer": "jtd-joint-v1"}
    args.output.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        with (args.data / f"{split}.jsonl").open(encoding="utf-8") as src:
            cases = [json.loads(line) for line in src if line.strip()][:args.limit]
        for mode in args.modes:
            key = _sha(json.dumps({k: config[k] for k in ("model", "revision", "lang", "prompts")}
                                  | {"split": split, "mode": mode, "max_model_len": args.max_model_len}, sort_keys=True))
            store = args.output / mode / split / "replies.jsonl"
            replies = {}
            if store.exists():
                for line in store.read_text(encoding="utf-8").splitlines():
                    r = json.loads(line)
                    if r.get("key") == key:
                        replies[r["case_id"]] = r["reply"]
            todo = [c for c in cases if c["case_id"] not in replies]
            if todo:
                if generate is None:
                    from sook.llm import Generator
                    generate = Generator(args.model, args.revision, args.backend, args.max_model_len)
                    config["model_commit"] = generate.commit
                with progress(len(todo), f"{mode}/{split}", "case") as bar:
                    texts = generate([prompt(c, mode, args.lang) for c in todo], TOKENS[mode], bar=bar)
                store.parent.mkdir(parents=True, exist_ok=True)
                with store.open("a", encoding="utf-8") as out:
                    for c, text in zip(todo, texts, strict=True):
                        replies[c["case_id"]] = text
                        out.write(json.dumps({"key": key, "case_id": c["case_id"], "reply": text}, ensure_ascii=False) + "\n")
            for cond, (preds, diag) in predictions(cases, replies, mode).items():
                rows, result = metrics(cases, preds, diag)
                folder = args.output / cond / split
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "predictions.jsonl").open("w", encoding="utf-8") as out:
                    for c, row in zip(cases, rows, strict=True):
                        out.write(json.dumps({**row, "prediction": preds.get(c["case_id"]),
                                              "diagnostics": diag.get(c["case_id"])}, ensure_ascii=False) + "\n")
                result = {"condition": cond, "split": split, "config": config, **result}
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
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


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
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse())

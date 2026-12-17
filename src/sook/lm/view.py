"""Scope, then answer (docs/44): the case as known at the query's cutoff, built from the model's own list.

The 2x2 diagnosis locates the failure: trained models use a correction logged after the cutoff (leak
effect +25-41 in every condition), and a second look at the same input does not fix it (CFR, docs/38 8).
Here the model first lists the records the query may not use (events and corrections logged after the
cutoff, rule versions issued after it); a program then rewrites the case without them (corrections
removed, such events' dates unknown, such versions removed, no cutoff left), and the model answers the
rewritten case. With the right list the rewrite keeps the gold answer exactly (checked on every case with
a cutoff, tests/test_view.py), so the answer step faces a case without a cutoff, where trained models do
best, and the scope step is a separate, checkable output.

  scope prompt   rules 1-7 + the scope rule + the case text  ->  {"late": ["E3", "C1", "R2.v3"]}
  view prompt    the usual answer prompt on the rewritten case (cases without a cutoff: the usual prompt)
"""
import copy
import json
from pathlib import Path

from benchmarks.joint_dependency.render import INSTRUCTIONS_NEUTRAL, render
from benchmarks.joint_dependency.resolver import key
from evaluation.jtd_llm import last_json
from sook.lm import real as R
from sook.lm.data import instruction

SCOPE_RULE = ('8. Scope: do not answer yet. List the ids of every record the query may not use because of its cutoff: '
              'events and corrections logged after the cutoff date, and rule versions issued after it. If the query '
              'gives no cutoff, the list is empty.\nAnswer with one JSON object: {"late": ["E3", "C1", "R2.v3"]}.')


def scope_instruction(lang="en"):
    return INSTRUCTIONS_NEUTRAL[lang].split("\n8. ")[0] + "\n" + SCOPE_RULE


def cutoff(data):
    return data["cutoff"] if R.is_real(data) else data["question"]["known_at"]


def late_records(data):
    """Ids the query may not use: events and corrections logged after the cutoff, versions issued after it."""
    if R.is_real(data):
        return R.late_records(data)
    k = cutoff(data)
    if k is None:
        return []
    ids = [e["id"] for e in data["events"] if e["recorded"] > k]
    ids += [c["id"] for c in data["corrections"] if c["recorded"] > k]
    ids += [v["id"] for r in data["rules"] for v in r["versions"] if v["promulgated"] > k]
    return sorted(ids, key=key)


def as_known(data, late, keep_cutoff=False):
    """The case without the records in `late`: their corrections and versions removed, their events' dates
    unknown, and no cutoff (or the same cutoff with `keep_cutoff`, which then excludes nothing more). With
    `late_records(data)` the resolver gives the same answer either way."""
    late = set(late)
    d = copy.deepcopy(data)
    d["events"] = [{**e, "date": None} if e["id"] in late else e for e in d["events"]]
    for r in d["rules"]:
        r["versions"] = [v for v in r["versions"] if v["id"] not in late]
    d["corrections"] = [c for c in d["corrections"] if c["id"] not in late]
    d["question"] = {**d["question"], "known_at": d["question"]["known_at"] if keep_cutoff else None,
                     "corrections": [c for c in d["question"]["corrections"] if c not in late]}
    return d


def scope_prompt(data, lang="en", style="list"):
    """`style` rule (docs/52): the model states the limit and a program derives the list. Real cases whose limit
    is a stated date only; every other case keeps the list."""
    if R.is_real(data):
        return R.scope_prompt(data, style)
    return scope_instruction(lang) + "\n\n" + render(data, lang, "neutral")


def by_rule(data, style):
    return style == "rule" and R.is_real(data) and R.kind(data) in R.BY


def scope_target(data, style="list"):  # real cases: the same {"late": [...]} object
    target = R.scope_rule(data) if by_rule(data, style) else {"late": late_records(data)}
    return json.dumps(target, ensure_ascii=False, separators=(", ", ": "))


def read_scope(text, data, style="list"):
    """(ids the reply excludes, its rule) of a scope reply; ids None when it cannot be read, rule None for a list."""
    if not by_rule(data, style):
        return parse_scope(text), None
    rule = R.read_rule(last_json(text), data)
    return (None if rule is None else R.rule_late(data, rule)), rule


def view_prompt(data, late, lang="en", keep_cutoff=False):
    """The answer prompt on the case as known; None when the rewrite cannot be rendered (e.g. a predicted
    list removes every version of a rule), so the caller falls back to the original prompt."""
    if R.is_real(data):
        return R.view_prompt(data, late, keep_cutoff)
    try:
        return instruction(lang) + "\n\n" + render(as_known(data, late, keep_cutoff), lang, "neutral")
    except (KeyError, ValueError, IndexError, TypeError):
        return None


def answer_instruction(data, lang="en"):
    return R.instruction(data) if R.is_real(data) else instruction(lang)


def case_text(data, lang="en"):
    return data["text"] if R.is_real(data) else render(data, lang, "neutral")


def record_ids(data):
    """Every record id of the case (the ids a scope list may name)."""
    if R.is_real(data):
        return R.record_ids(data)
    ids = [e["id"] for e in data["events"]] + [c["id"] for c in data["corrections"]]
    return ids + [v["id"] for r in data["rules"] for v in r["versions"]]


def leak_values(data):
    """{output: value} the answer takes if the records after the cutoff are used, where that differs from gold."""
    if R.is_real(data):
        return R.leak_values(data)
    from sook.lm.critique import leaked
    return leaked(data)


def parse_scope(text):
    """The listed ids, or None when the reply has no {"late": [...]}."""
    obj = last_json(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("late"), list):
        return None
    return [x for x in obj["late"] if isinstance(x, str)]


def scope_score(pairs):
    """[(predicted ids or None, gold ids)] -> exact-set rate, id precision and recall, unparsed share."""
    exact = tp = fp = fn = unparsed = 0
    for pred, gold in pairs:
        if pred is None:
            unparsed += 1
            pred = []
        p, g = set(pred), set(gold)
        exact += p == g
        tp, fp, fn = tp + len(p & g), fp + len(p - g), fn + len(g - p)
    n = len(pairs)
    return {"cases": n, "exact": exact / n if n else None, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None, "unparsed": unparsed / n if n else None}


def load_inputs(split, v2=Path("data/processed/jtd-v2"), factorial=Path("data/processed/jtd-factorial"),
                real=Path("data/processed/real")):
    """{example id: case input} for an lm split name (train, dev, v2-<split>, f-<split>, rs-<split>, ra-<split>);
    train and dev also take the SOOK-Real cases when that folder is present."""
    if R.real_split(split):
        return R.load_inputs(split, real)
    if split.startswith("v2-"):
        sources = [("v2", v2 / f"{split[3:]}.jsonl")]
    elif split.startswith("f-"):
        sources = [("f", factorial / f"{split[2:]}.jsonl")]
    else:
        sources = [("v2", v2 / f"{split}.jsonl"), ("f", factorial / f"{split}.jsonl")]
    out = R.load_inputs(split, real) if not split.startswith(("v2-", "f-")) else {}
    for source, path in sources:
        with path.open(encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                out[f"{source}:{c['case_id']}"] = c["input"]
    return out

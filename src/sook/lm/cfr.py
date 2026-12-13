"""Calibrated failure repair (CFR, docs/38): per-output confidence, failure-library corruption of gold
answers, the repair prompt, the RLCR reward, and the calibration and repair metrics.

An output's value is a version id (string) or a decision [label, amount], as in example["gold"].

Draft    {"versions": ..., "decisions": ..., "confidence": {"R1": 0.83, ...}}: the answer, then one
         confidence per output. Supervised targets are (c + 1) / (K + 2) from K own samples (drafts.py).
Repair   the example's prompt, then a draft answer (values or "?") and the outputs to re-check; the
         target is the gold answer. Training drafts come from `corrupt`: one failure answer (an own wrong
         sample, a shortcut's wrong outputs, or the paired world's gold) copied into the gold answer with
         probability t per differing output, plus masks. Flags mark the corrupted outputs, a few correct
         ones (false alarms) and miss a few corrupted ones (confident errors, weighted 1 + gamma).
RLCR     per-output reward 1[right] - (q - 1[right])^2, averaged; -1 when the reply does not parse.
"""
import json
import math
from itertools import groupby

from evaluation.jtd_llm import answer, last_json
from sook.lm.data import render

MASK = "?"
MIX = {"own": 0.4, "shortcut": 0.3, "twin": 0.2, "mask": 0.1}
P_COPY = 0.2          # drafts left as gold (the repair must copy)
T_MIN = 0.3           # corruption level t ~ U(T_MIN, 1)
P_MASK = 0.1          # extra masking per output: P_MASK * t
P_FALSE_FLAG = 0.15   # a correct output flagged anyway
P_MISS = 0.2          # a corrupted (unmasked) output left unflagged: a confident error
REPAIR_NOTE = ("Draft answer to re-check:\n{draft}\nOutputs to re-check: {flags}\n"
               "Re-derive the outputs to re-check from the records and the query. Keep the other outputs unless "
               "the records show that they are wrong. Reply with the final answer as JSON with \"versions\" and "
               "\"decisions\" only.")


# --- parsing --------------------------------------------------------------------------------------

def outputs_of(obj):
    """{output id: value} of a parsed reply (decisions as [label, amount]); {} when there is none."""
    pred = answer(obj)
    out = dict(pred["versions"])
    for d, v in pred["decisions"].items():
        out[d] = [v.get("label"), v.get("amount")]
    return out


def confidence_of(obj, fields):
    """{output id: confidence in [0, 1] or None} from a reply's "confidence" object."""
    raw = obj.get("confidence") if isinstance(obj, dict) else None
    raw = raw if isinstance(raw, dict) else {}
    out = {}
    for f in fields:
        try:
            v = float(raw.get(f))
        except (TypeError, ValueError):
            v = None
        out[f] = v if v is not None and math.isfinite(v) and 0 <= v <= 1 else None
    return out


def confidence_target(correct, k):
    return round((correct + 1) / (k + 2), 2)


def draft_record(ex, replies):
    """Own samples of one example: per-output correct counts, confidence targets, distinct wrong answers."""
    outs = []
    for text in replies:
        obj = last_json(text)
        outs.append(outputs_of(obj) if obj is not None else None)
    k = len(replies)
    correct = {f: sum(o is not None and o.get(f) == g for o in outs) for f, g in ex["gold"].items()}
    failures, seen = [], set()
    for o in outs:
        if o is None:
            continue
        wrong = {f: o[f] for f in ex["gold"] if f in o and o[f] != ex["gold"][f]}
        sig = json.dumps(sorted(wrong.items()), default=str)
        if wrong and sig not in seen:
            seen.add(sig)
            failures.append(wrong)
    return {"id": ex["id"], "k": k, "correct": correct,
            "confidence": {f: confidence_target(correct[f], k) for f in ex["fields"]},
            "failures": failures, "unparsed": sum(o is None for o in outs), "replies": replies}


# --- corruption, flags, prompts --------------------------------------------------------------------

def library(ex, record=None, twin=None, own=True):
    """Failure answers of one world by source: {source: [{output: wrong value}]}."""
    lib = {"own": list(record["failures"]) if own and record else [],
           "shortcut": [n["outputs"] for n in ex["negatives"]],
           "twin": [twin] if twin else []}
    return {s: [{f: v for f, v in fail.items() if f in ex["gold"] and v != ex["gold"][f]} for fail in fails]
            for s, fails in lib.items()}


def corrupt(ex, lib, rng):
    """(draft values, corrupted outputs, masked outputs, source) for one world."""
    mix = MIX
    gold, fields = ex["gold"], ex["fields"]
    draft = {f: gold[f] for f in fields}
    if rng.random() < P_COPY:
        return draft, set(), set(), "copy"
    t = rng.uniform(T_MIN, 1.0)
    sources = [s for s in ("own", "shortcut", "twin") if mix.get(s, 0) > 0 and any(lib.get(s, ()))]
    weights = [mix[s] for s in sources]
    if mix.get("mask", 0) > 0 or not sources:
        sources.append("mask")
        weights.append(mix.get("mask", 0) or 1.0)
    source = rng.choices(sources, weights)[0]
    if source == "mask":
        for f in fields:
            if rng.random() < t:
                draft[f] = MASK
        if all(v != MASK for v in draft.values()):
            draft[rng.choice(fields)] = MASK
    else:
        fail = rng.choice([x for x in lib[source] if x])
        moved = [f for f in sorted(fail) if rng.random() < t]
        for f in moved or [rng.choice(sorted(fail))]:
            draft[f] = fail[f]
        for f in fields:
            if rng.random() < P_MASK * t:
                draft[f] = MASK
    corrupted = {f for f in fields if draft[f] != gold[f]}
    masked = {f for f in fields if draft[f] == MASK}
    return draft, corrupted, masked, source


def training_flags(ex, corrupted, masked, rng, everything=False):
    """Outputs marked for re-checking in a training repair example (in answer order)."""
    if everything:
        return list(ex["fields"])
    flags = []
    for f in ex["fields"]:
        if f in masked or (f in corrupted and rng.random() >= P_MISS) or (f not in corrupted and rng.random() < P_FALSE_FLAG):
            flags.append(f)
    return flags


def confidence_flags(fields, confidence, tau):
    """Outputs whose confidence is below tau or missing (inference)."""
    return [f for f in fields if confidence.get(f) is None or confidence[f] < tau]


def render_draft(ex, values):
    versions = {r: values.get(r, MASK) for r in ex["answer"]["versions"]}
    decisions = {}
    for d in ex["answer"]["decisions"]:
        v = values.get(d, MASK)
        if v == MASK or not isinstance(v, (list, tuple)) or len(v) != 2:
            decisions[d] = {"label": MASK, "amount": MASK}
        else:
            decisions[d] = {"label": v[0], "amount": v[1]}
    return render({"versions": versions, "decisions": decisions})


def repair_prompt(ex, values, flags):
    return ex["prompt"] + "\n\n" + REPAIR_NOTE.format(draft=render_draft(ex, values), flags=", ".join(flags) or "none")


def value_spans(text, fields):
    """{output id: (start, end)} of each output's value in a rendered answer (its first occurrence)."""
    decoder, spans = json.JSONDecoder(), {}
    for f in fields:
        key = f'"{f}": '
        at = text.find(key)
        if at < 0:
            raise ValueError(f"{f} not in {text[:80]!r}")
        start = at + len(key)
        _, end = decoder.raw_decode(text, start)
        spans[f] = (start, end)
    return spans


def token_weights(offsets, spans, gamma):
    """Weight 1 + gamma on the tokens that overlap any span, 1 elsewhere (one per offset)."""
    out = []
    for s, e in offsets:
        heavy = any(s < b and a < e for a, b in spans.values())
        out.append(1.0 + gamma if heavy else 1.0)
    return out


# --- RLCR -----------------------------------------------------------------------------------------

def rlcr_terms(ex, text):
    """(mean accuracy, mean Brier) over the example's outputs, or None when the reply does not parse.
    A missing or out-of-range confidence costs the maximal Brier term (1)."""
    obj = last_json(text)
    if obj is None:
        return None
    got, conf = outputs_of(obj), confidence_of(obj, ex["fields"])
    hits = {f: float(got.get(f) == g) for f, g in ex["gold"].items()}
    brier = [1.0 if conf.get(f) is None else (conf[f] - c) ** 2 for f, c in hits.items()]
    return sum(hits.values()) / len(hits), sum(brier) / len(brier)


def reward_rlcr(ex, text):
    terms = rlcr_terms(ex, text)
    return -1.0 if terms is None else terms[0] - terms[1]


# --- metrics --------------------------------------------------------------------------------------

def calibration(items, bins=10):
    """Per-output calibration of (confidence or None, right) items: ECE, Brier, AURC. A missing confidence
    counts as 0, as at inference (the output is re-checked); None everywhere when no output has one."""
    missing = sum(q is None for q, _ in items)
    res = {"n": len(items), "missing": missing}
    if missing == len(items):
        return {**res, "ece": None, "brier": None, "aurc": None, "confidence": None, "accuracy": None}
    given = [(0.0 if q is None else q, float(c)) for q, c in items]
    by = {}
    for q, c in given:
        by.setdefault(min(int(q * bins), bins - 1), []).append((q, c))
    ece = sum(len(b) / len(given) * abs(sum(c for _, c in b) / len(b) - sum(q for q, _ in b) / len(b)) for b in by.values())
    # risk-coverage: outputs with equal confidence enter together, so their order does not matter
    seen, errors, area = 0, 0.0, 0.0
    for _, block in groupby(sorted(given, key=lambda x: -x[0]), key=lambda x: x[0]):
        block = list(block)
        seen += len(block)
        errors += sum(1 - c for _, c in block)
        area += len(block) * errors / seen
    return {**res, "ece": ece, "brier": sum((q - c) ** 2 for q, c in given) / len(given),
            "aurc": area / len(given), "confidence": sum(q for q, _ in given) / len(given),
            "accuracy": sum(c for _, c in given) / len(given)}


def repair_counts(examples, draft, final, flags):
    """Counts behind r, p, b, s and the edit rate (docs/38 3.1) over every output of `examples`."""
    k = dict.fromkeys(("outputs", "flagged", "flagged_draft_right", "flagged_final_right", "unflagged_right",
                       "broken", "unflagged_wrong", "rescued", "wrong", "wrong_flagged", "edited"), 0)
    for e in examples:
        i, marked = e["id"], set(flags.get(e["id"], ()))
        for f, g in e["gold"].items():
            d_ok, f_ok = draft[i].get(f) == g, final[i].get(f) == g
            k["outputs"] += 1
            k["edited"] += draft[i].get(f) != final[i].get(f)
            k["wrong"] += not d_ok
            if f in marked:
                k["flagged"] += 1
                k["flagged_draft_right"] += d_ok
                k["flagged_final_right"] += f_ok
                k["wrong_flagged"] += not d_ok
            elif d_ok:
                k["unflagged_right"] += 1
                k["broken"] += not f_ok
            else:
                k["unflagged_wrong"] += 1
                k["rescued"] += f_ok
    return k


def repair_rates(k):
    """r, p, b, s, flag rate, precision, recall, edit rate from `repair_counts` (pooled counts)."""
    div = lambda a, b: a / b if b else None  # noqa: E731
    return {"r": div(k["flagged_final_right"], k["flagged"]), "p": div(k["flagged_draft_right"], k["flagged"]),
            "b": div(k["broken"], k["unflagged_right"]), "s": div(k["rescued"], k["unflagged_wrong"]),
            "flag_rate": div(k["flagged"], k["outputs"]), "flag_precision": div(k["wrong_flagged"], k["flagged"]),
            "flag_recall": div(k["wrong_flagged"], k["wrong"]), "edit_rate": div(k["edited"], k["outputs"])}

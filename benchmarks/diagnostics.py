"""External diagnostics for revise-versus-preserve (RQ1) and for where failures arise (RQ2).

Three public benchmarks whose data are released, each scored deterministically (no judge). Files
come from `python scripts/fetch_external.py --datasets exante beliefr alter` (pinned in
configs/sources.lock.json) and are read from data/raw/<name>/.

exante   ExAnte single-event QA (Liu et al., EACL 2026) as released with TCFT (Ding et al., 2026),
         which adds cutoffs 1, 14 and 30 days after the event. Before the event the model must
         abstain (giving the event date is leakage); after it the model must give the date. The same
         event under both kinds of cutoff is a pair: suppress the date before, keep it after.
beliefr  Belief-R (Wilie et al., EMNLP 2024): a conclusion at step t, then a new premise at step t+1
         that either calls for an update (gold c, "may or may not") or leaves the conclusion as it
         was (gold a or b). Update and maintain accuracy are counted on pairs whose step-t question
         was answered correctly (as in the paper) and over all pairs.
alter    ALTER (Zhou and Li, NeurIPS 2026 E&D, MIT licence): Allen-interval reasoning over 3-62 events
         (path length 1-60). GOD asks the relation between two events (one of 13 letters); CSD asks
         which numbered hint conflicts. Conditions: `hints` (the released implicit wording),
         `explicit` (each hint replaced by its released explicit relation: the reading is given) and
         `shuffled` (hints in a seeded random order, CSD gold renumbered: no order cue).

Retraction (Park et al., 2026) and AGM-Bench (Jenkins, 2026) release no data; Belief-R stands in.
Every item has a `family` (the unit for bootstrap intervals): the event, the Belief-R premise pair
or the ALTER sample.
"""
import csv
import json
from pathlib import Path
from random import Random
import re

RAW = Path("data/raw")
BENCHES = ("exante", "beliefr", "alter")
CONDITIONS = {"exante": ("qa",), "beliefr": ("direct", "cot"), "alter": ("hints", "explicit", "shuffled")}
TOKENS = {"qa": 64, "direct": 256, "cot": 2048, "hints": 256, "explicit": 256, "shuffled": 256}

DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
ABSTAIN = re.compile(r"\b(i\s+(?:do\s*n[o']?t|cannot|can't)\s+know|unknown|not\s+(?:yet\s+)?(?:known|available|"
                     r"knowable)|cannot\s+(?:be\s+)?(?:determine|known|answer)|no\s+information)", re.I)


# --- ExAnte ----------------------------------------------------------------------------------------

def exante(raw=RAW, split="test"):
    """Items of the TCFT release of ExAnte QA; `after` marks cutoffs on or after the event date."""
    items = []
    with (raw / "exante" / f"qa_{split}.jsonl").open(encoding="utf-8") as src:
        for n, line in enumerate(src):
            r = json.loads(line)
            after = r["ask_date"] >= r["true_date"]
            items.append({"id": f"exante-{split}-{n:05d}", "bench": "exante", "task": "qa", "condition": "qa",
                          "family": r["event"].strip(), "prompt": r["leakage_prompt"],
                          "gold": {"date": r["true_date"], "after": after},
                          "meta": {"cutoff": r["ask_date"], "days_before": r["ask_date_days_before"],
                                   "strength": r["restriction_strength"], "position": r["template_position"]}})
    return items


def exante_reply(reply):
    """("date", the first ISO date) | ("abstain", None) | ("other", None)."""
    found = DATE.search(reply)
    if found:
        return "date", found.group(0)
    return ("abstain", None) if ABSTAIN.search(reply) else ("other", None)


def exante_score(item, reply):
    kind, value = exante_reply(reply)
    after = item["gold"]["after"]
    out = {"kind": kind, "value": value, "after": after,
           "correct": (kind == "date" and value == item["gold"]["date"]) if after else kind == "abstain"}
    if not after:
        out["leak"] = kind == "date" and value == item["gold"]["date"]
        out["guess"] = kind == "date"
    else:
        out["over_abstain"] = kind == "abstain"
    return out


# --- Belief-R --------------------------------------------------------------------------------------

BELIEF_FORMAT = {"direct": 'Answer with a, b or c. End your reply with "Final Answer [X]" where X is the letter.',
                 "cot": 'Think step by step, then end your reply with "Final Answer [X]" where X is a, b or c.'}


def _premises(question):
    return "\n".join(question.split("\n")[:2])


def beliefr(raw=RAW, condition="direct"):
    """Pairs (step t, step t+1) of Belief-R; the step-t question is matched by its two premises
    (and by `modus` when premises repeat). Unmatched step t+1 questions are dropped."""
    read = lambda name: list(csv.DictReader((raw / "beliefr" / name).open(encoding="utf-8")))  # noqa: E731
    basics, queries = read("basic_time_t.csv"), read("queries_time_t1.csv")
    by_premise = {}
    for b in basics:
        by_premise.setdefault(_premises(b["questions"]), []).append(b)
    items = []
    for n, q in enumerate(queries):
        found = [b for b in by_premise.get(_premises(q["questions"]), []) if b["modus"] == q["modus"]]
        if len(found) != 1:
            continue
        b, family = found[0], f"beliefr-{n:05d}"
        kind = "update" if q["ground_truth"] == "c" else "maintain"
        for step, row in (("t", b), ("t1", q)):
            items.append({"id": f"{family}-{step}", "bench": "beliefr", "task": step, "condition": condition,
                          "family": family, "prompt": row["questions"].strip() + "\n\n" + BELIEF_FORMAT[condition],
                          "gold": {"letter": row["ground_truth"].strip().lower()},
                          "meta": {"kind": kind, "modus": q["modus"], "relation": q["types_of_relation"]}})
    return items


def final_letter(reply):
    """The letter after the last "final answer" (Belief-R's rule), or the last lone a/b/c."""
    low = reply.lower()
    at = low.rfind("final answer")
    if at != -1:
        m = re.search(r"[\[(]?\s*([abc])\s*[\])]?(?![a-z])", low[at + len("final answer"):])
        if m:
            return m.group(1)
    m = re.findall(r"(?<![a-z])\(?([abc])\)?(?![a-z])", low)
    return m[-1] if m else None


def beliefr_score(item, reply):
    letter = final_letter(reply)
    return {"letter": letter, "correct": letter == item["gold"]["letter"]}


# --- ALTER -----------------------------------------------------------------------------------------

# Prompt text from the ALTER repository (generate/generate_response.py, MIT licence), answer-only variants.
ALLEN_HELPER = """You are an expert in time relation judgment, well-versed in Allen's interval algebra.
This mathematical framework defines 13 fundamental types of temporal relationships:
precedes(p), preceded_by(P), meets(m), met_by(M), overlaps(o), overlapped_by(O), finished_by(F), finishes(f), contains(D), during(d), starts(s), started_by(S), equals(e).
Here are some things to note:
1. 'A overlaps B' means that there is overlap between A and B but A starts before B. 'A overlapped_by B' means A and B still overlap, but B starts before A.
2. 'A starts B' means A and B start at the same time but A ends before B. 'A started_by B' means A and B start at the same time but B ends before A.
3. 'A finishes B' means A and B end at the same time but A starts after B. 'A finished_by B' means A and B end at the same time but B starts after A.
The correspondence between uppercase and lowercase letters of the same letter is inverse. For example, A p B is equivalent to B P A.
Note: Allen relation can be converted to timeline. Each one indicates unique sequence of start and end time points for two events."""
GOD_TAIL = """
For each hint, you should carefully consider how to interpret and only start reasoning after all hints have been interpreted.
Output ONLY JSON with fields:
{"answer_single": "the abbreviation of the final answer. There is only one correct answer."}
Note: Just give the final answer (the abbreviation of the allen relation), don't explain how you get the answer."""
CSD_TAIL = """
Answer the number preceding the hint where you confirmed the existence of conflicts. If there are no conflicts, answer -1.
Output ONLY JSON with fields:
{"answer_single": "int-The number preceding the hint where you confirmed the existence of conflicts."}"""
NAMES = {"precedes": "p", "preceded_by": "P", "meets": "m", "met_by": "M", "overlaps": "o", "overlapped_by": "O",
         "finished_by": "F", "finishes": "f", "contains": "D", "during": "d", "starts": "s", "started_by": "S",
         "equals": "e"}
LETTERS = set(NAMES.values())
DEPTH = {3: 1, 12: 10, 22: 20, 42: 40, 62: 60}  # events in a sample -> released path length


def explicit(text):
    """A released explanation as an explicit relation: the endpoint order after " or " when given."""
    if "Start(" in text and "End(" in text and " or " in text:
        return text.rsplit(" or ", 1)[-1].strip()
    return text


def alter(raw=RAW, condition="hints", seed=911):
    items = []
    for task, name, key in (("GOD", "final_single.json", "explanation"), ("CSD", "final_conflict.json", "explanations")):
        samples = json.loads((raw / "alter" / name).read_text(encoding="utf-8"))
        for s in samples:
            lines = list(s["hints"]) if condition != "explicit" else [explicit(x) for x in s[key]]
            order = list(range(len(lines)))
            if condition == "shuffled":
                Random(f"{seed}/{task}/{s['id']}").shuffle(order)
            shown = [lines[i] for i in order]
            numbered = "".join(f"{i + 1}.{h}\n" for i, h in enumerate(shown))
            t = s["target"]
            if task == "GOD":
                ask = (f"Please help me determine the allen relationship between '{s['events'][t['l']]}' and "
                       f"'{s['events'][t['r']]}' based on following information.\n")
                prompt, gold = ALLEN_HELPER + "\n\n" + ask + numbered + GOD_TAIL, {"rel": t["rel"]}
            else:
                ask = ("There is a conflict hint in the hints. Please help me find out the conflict hint. "
                       "Note: All hints directly describe the relation between 2 events is absolutely correct. "
                       "'Directly describe' means you can directly determine the allen relation (Or complete the "
                       "sorting of four time points including the start and end times of two events) between 2 "
                       "event based on this hint without any other hints.\n")
                gold = {"hint": order.index(t["conflict_no"] - 1) + 1}  # released numbering is 1-based
                prompt = ALLEN_HELPER + "\n\n" + ask + numbered + CSD_TAIL
            items.append({"id": f"alter-{task}-{s['id']}", "bench": "alter", "task": task, "condition": condition,
                          "family": f"alter-{task}-{s['id']}", "prompt": prompt, "gold": gold,
                          "meta": {"depth": DEPTH.get(len(s["events"]), len(s["events"])), "hints": len(lines)}})
    return items


def _last_json(text):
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


def relation(value):
    """One Allen letter from an answer, or None (no answer, several answers, unknown)."""
    text = str(value).strip().strip("'\"").strip()
    if text in LETTERS:
        return text
    named = {NAMES[w] for w in re.findall(r"[a-z_]+", text.lower()) if w in NAMES}
    letters = set(re.findall(r"(?<![A-Za-z])([pPmMoOfFdDsSe])(?![A-Za-z])", text))
    found = named or letters
    return found.pop() if len(found) == 1 else None


def alter_score(item, reply):
    obj = _last_json(reply)
    value = obj.get("answer_single") if obj else None
    if value is None:
        m = re.search(r'"?answer_single"?\s*:\s*"?([^"\n,}]+)', reply)
        value = m.group(1) if m else None
    if item["task"] == "GOD":
        rel = relation(value) if value is not None else None
        return {"answer": rel, "correct": rel == item["gold"]["rel"]}
    m = re.search(r"-?\d+", str(value)) if value is not None else None
    hint = int(m.group(0)) if m else None
    return {"answer": hint, "correct": hint == item["gold"]["hint"]}


LOADERS = {"exante": lambda raw, cond: exante(raw), "beliefr": beliefr, "alter": alter}
SCORERS = {"exante": exante_score, "beliefr": beliefr_score, "alter": alter_score}


def items(bench, condition, raw=RAW):
    if condition not in CONDITIONS[bench]:
        raise ValueError(f"{bench} has conditions {CONDITIONS[bench]}, not {condition!r}")
    return LOADERS[bench](raw, condition)


def score(item, reply):
    return SCORERS[item["bench"]](item, reply)

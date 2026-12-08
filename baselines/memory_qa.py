"""Question answering over a dated context: full context, BM25 and dense retrieval, and three fact memories.

All methods use one LLM and one answer prompt; they differ only in what memory reaches it.
The three fact memories share one extraction (each context item is read once, with its arrival
date) and differ only in how facts are stored:

  mem_latest      destructive (Mem0-style update): per (subject, attribute) only the latest fact
  mem_append      every fact kept, without dates or replacement marks
  mem_bitemporal  every fact kept with when it arrived, when it holds in the world, its
                  condition, and which later fact on the same subject and attribute replaced it

So mem_latest vs mem_bitemporal isolates keeping replaced facts, and mem_append vs
mem_bitemporal isolates the time fields. Budgets are in model tokens (`count`).
"""
from collections import defaultdict
from functools import lru_cache
import json
import re

ANSWER = """Answer the question from the memory below. {note}
{asked}
Memory:
{memory}

Question: {question}
Answer briefly. If the memory does not tell, say you do not know."""
NOTES = {
    "context": "Items are listed in the order they arrived; a later item may update or correct an earlier one.",
    "mem_latest": "Each line is the latest known fact about a subject's attribute.",
    "mem_append": "Each line is a fact, in the order the facts arrived; a later fact may update an earlier one.",
    "mem_bitemporal": ("Each line is a fact with the day it arrived, when it holds in the world if known, and a "
                       "condition if any. Replaced facts are kept and marked with the fact that replaced them: use "
                       "them for questions about the past, and the latest applicable fact for the present."),
}
EXTRACT = """List the facts stated in the text below, one JSON object per line:
{{"item": item number, "subject": ..., "attribute": ..., "value": ..., "valid_from": "YYYY-MM-DD" or null, "valid_until": "YYYY-MM-DD" or null, "condition": ... or null}}
- subject: who or what the fact is about (a name, or "user" for the person talking to the assistant).
- attribute: the property, e.g. "residence", "employer", "team", "location".
- value: its value as stated.
- valid_from, valid_until: when the fact holds in the world, only if the text says; resolve relative dates against the item's date.
- condition: a circumstance under which the value holds (e.g. "in summer"), else null.
Include changes and corrections as new facts. Write only the JSON lines; write nothing if there are no facts.

{text}"""
WORD = re.compile(r"\w+")
CHUNK = 400  # retrieval chunk size in model tokens


def item_text(item):
    return f"[item {item.index}{' | ' + item.date if item.date else ''}] {item.text}"


def _bm25(docs, query):
    from rank_bm25 import BM25Okapi
    tokens = [WORD.findall(d.lower()) or ["_"] for d in docs]
    return BM25Okapi(tokens).get_scores(WORD.findall(query.lower()))


def prompt(question, memory, note):
    asked = f"The question is asked on {question.date}.\n" if question.date else ""
    return ANSWER.format(note=NOTES[note], asked=asked, memory=memory, question=question.text)


def full_context(case, question, count, budget):
    """The latest visible items that fit, in arrival order."""
    picked, used = [], 0
    for item in reversed(case.items[:question.visible]):
        cost = count(item_text(item))
        if used + cost > budget:
            break
        picked.append(item)
        used += cost
    return prompt(question, "\n\n".join(map(item_text, reversed(picked))), "context")


@lru_cache(maxsize=256)  # every question of a case re-chunks the same items
def chunks(items, count, size):
    """Items split at line breaks into pieces of about `size` tokens, keeping item number and date."""
    out = []
    for item in items:
        lines, current = item.text.splitlines() or [""], []
        for line in lines:
            if current and count("\n".join(current + [line])) > size:
                out.append((item, "\n".join(current)))
                current = []
            current.append(line)
        out.append((item, "\n".join(current)))
    return out


def rag(case, question, count, budget, size=CHUNK, scores=None):
    """Top-scoring chunks that fit, in arrival order. Scores are BM25 unless given (dense retrieval
    computes them in a separate GPU step, one per chunk of the visible items)."""
    pieces = chunks(tuple(case.items[:question.visible]), count, size)
    if scores is None:
        scores = _bm25([text for _, text in pieces], question.text)
    elif len(scores) != len(pieces):
        raise ValueError(f"{len(scores)} retrieval scores for {len(pieces)} chunks: rerun `retrieve` "
                         "with the same answer model")
    picked, used = [], 0
    for i in sorted(range(len(pieces)), key=lambda i: -scores[i]):
        item, text = pieces[i]
        cost = count(text) + 12
        if used + cost > budget:
            continue
        picked.append(i)
        used += cost
    memory = "\n\n".join(f"[item {pieces[i][0].index}{' | ' + pieces[i][0].date if pieces[i][0].date else ''}] "
                         f"{pieces[i][1]}" for i in sorted(picked))
    return prompt(question, memory, "context")


# --- fact memories -------------------------------------------------------------------------------

def units(items, count, size):
    """Consecutive items grouped (or long items split) into extraction units of about `size` tokens."""
    out, current, used = [], [], 0
    for item, text in chunks(tuple(items), count, size):
        cost = count(text)
        if current and used + cost > size:
            out.append(current)
            current, used = [], 0
        current.append((item, text))
        used += cost
    if current:
        out.append(current)
    return out


def extraction_prompt(unit):
    text = "\n\n".join(f"[item {item.index}{' | ' + item.date if item.date else ''}] {text}" for item, text in unit)
    return EXTRACT.format(text=text)


def parse_facts(output, unit):
    """Facts from extraction output; a fact naming no item of the unit is put on its first item."""
    by_index = {item.index: item for item, _ in unit}
    facts = []
    for match in re.finditer(r"\{[^{}]*\}", output):
        try:
            fact = json.loads(match[0])
        except ValueError:
            continue
        if not all(isinstance(fact.get(k), (str, int, float)) and str(fact.get(k)).strip()
                   for k in ("subject", "attribute", "value")):
            continue
        try:
            index = int(fact.get("item"))
        except (TypeError, ValueError):
            index = None
        item = by_index.get(index, unit[0][0])
        facts.append({"item": item.index, "date": item.date, **{k: str(fact[k]).strip() for k in
                     ("subject", "attribute", "value")},
                      **{k: fact.get(k) if isinstance(fact.get(k), str) and fact.get(k).strip() else None
                         for k in ("valid_from", "valid_until", "condition")}})
    return facts


def key(fact):
    norm = lambda s: " ".join(WORD.findall(s.lower().replace("the user", "user")))  # noqa: E731
    return norm(fact["subject"]), norm(fact["attribute"])


def annotate(facts):
    """Facts in arrival order, each with the index of the next fact on its key that changed the value."""
    facts = sorted(facts, key=lambda f: f["item"])
    later = {}
    by_key = defaultdict(list)
    for n, fact in enumerate(facts):
        for m in by_key[key(fact)]:
            if m not in later and facts[m]["value"].lower() != fact["value"].lower():
                later[m] = n
        by_key[key(fact)].append(n)
    return facts, later


def line(n, fact, mode, replaced_by=None, facts=None):
    body = f"{fact['subject']} | {fact['attribute']}: {fact['value']}"
    if mode != "mem_bitemporal":
        return body
    arrived = fact["date"] or f"item {fact['item']}"
    holds = (f" | holds {fact['valid_from'] or '?'} to {fact['valid_until'] or 'open'}"
             if fact["valid_from"] or fact["valid_until"] else "")
    condition = f" | condition: {fact['condition']}" if fact["condition"] else ""
    replaced = ""
    if replaced_by is not None:
        newer = facts[replaced_by]
        replaced = f" | replaced by #{replaced_by} (arrived {newer['date'] or 'item ' + str(newer['item'])})"
    return f"#{n} [arrived {arrived}] {body}{holds}{condition}{replaced}"


def memory_view(facts, case, question, mode, count, budget):
    """The memory text one fact store gives for `question` (facts from visible items only)."""
    seen = {item.index for item in case.items[:question.visible]}
    visible = [f for f in facts if f["item"] in seen]
    ordered, later = annotate(visible)
    if mode == "mem_latest":
        latest = {}
        for n, fact in enumerate(ordered):
            latest[key(fact)] = n
        keep = sorted(latest.values())
    else:
        keep = list(range(len(ordered)))
    lines = {n: line(n, ordered[n], mode, later.get(n), ordered) for n in keep}
    if sum(count(t) for t in lines.values()) > budget:
        # Too many facts: keep whole keys, most relevant first, so a fact's history stays together.
        scores = _bm25([lines[n] for n in keep], question.text)
        groups = defaultdict(list)
        for n in keep:
            groups[key(ordered[n])].append(n)
        best = {k: max(scores[keep.index(n)] for n in ns) for k, ns in groups.items()}
        chosen, used = set(), 0
        for k in sorted(groups, key=lambda k: -best[k]):
            cost = sum(count(lines[n]) for n in groups[k])
            if used + cost <= budget:
                chosen.update(groups[k])
                used += cost
        keep = sorted(chosen)
    return prompt(question, "\n".join(lines[n] for n in keep) or "(no facts)", mode)


MEMORIES = ("mem_latest", "mem_append", "mem_bitemporal")
METHODS = ("full", "rag", "rag_dense", *MEMORIES)

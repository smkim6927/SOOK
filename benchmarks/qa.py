"""Public benchmarks as dated memory: cases of context items in arrival order, and questions.

Each dataset becomes `Case`s: the context items one memory would receive, in arrival order,
with the date the source gives (None when only order is known), and the `Question`s asked of
that context. A question sees only `items[:visible]` (MemConflict: the sessions up to the one
it is asked in) and carries the day it is asked when the source says. Gold answers and source
annotations (profiles, evidence flags, conflict labels) never enter an item.

| dataset | case | items | questions |
|---|---|---|---|
| memconflict | one persona | dated chat sessions | after each session, typed dynamic / static / conditional |
| longmemeval | one question's haystack | dated chat sessions | one per case, asked on `question_date` |
| memoryagentbench | one Conflict Resolution context | numbered facts (a larger number is newer) | 100 per context |
| minteval | one case | timestamped or ordered events | simple, counting, history, ordering, multi-hop |
| atoke | one edit chain | time-qualified statements, old value first | the value in the old and the new period |

AToKe is a knowledge-editing benchmark; here its edit chain is given as context statements
(recast), so it tests reading time-qualified updates, not editing model weights.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
from random import Random
import re

from benchmarks.adapters.native import source_rows

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Item:
    index: int
    date: str | None
    text: str


@dataclass(frozen=True)
class Question:
    qid: str
    kind: str
    text: str
    answers: tuple[str, ...]
    visible: int
    date: str | None = None


@dataclass(frozen=True)
class Case:
    dataset: str
    case_id: str
    items: tuple[Item, ...]
    questions: tuple[Question, ...]


def turn_text(turn):
    """One chat turn as "role: content". A few MemConflict assistant turns are malformed
    ({"assistant": "...text..."}, {"assistant": {"content": ...}}); read the text wherever it is."""
    role = turn.get("role") or next((k for k in ("assistant", "user") if k in turn), "speaker")
    content = turn.get("content")
    if not isinstance(content, str):
        nested = [v["content"] for v in turn.values() if isinstance(v, dict) and isinstance(v.get("content"), str)]
        loose = [v for v in turn.values() if isinstance(v, str) and v not in ("content", "assistant", "user")]
        content = (nested or sorted(loose, key=len, reverse=True) or [""])[0]
    return f"{role}: {content}"


def dialogue(turns):
    return "\n".join(turn_text(t) for t in turns)


def memconflict(path):
    for row in source_rows(path):
        items, questions = [], []
        for count, session in enumerate(row["Full_Session_Chain"], 1):
            turns = [t for key in sorted(session["Session_Dialogue"], key=lambda k: int(k.rsplit("_", 1)[1]))
                     for t in session["Session_Dialogue"][key]]
            items.append(Item(count - 1, session["Date"], dialogue(turns)))
            for q in session["Session_Questions"]:
                questions.append(Question(f"{row['ID']}/{session['Session_ID']}/{q['question_id']}",
                                          q["conflict_type"], q["question"], (str(q["answer"]),), count,
                                          session["Date"]))
        yield Case("memconflict", row["ID"], tuple(items), tuple(questions))


def _session_time(text):
    """'2023/05/20 (Sat) 02:21' -> sortable '2023/05/20 02:21'."""
    return re.sub(r"\s*\(\w+\)\s*", " ", text).strip()


def longmemeval(path):
    for row in source_rows(path):
        sessions = sorted(zip(row["haystack_dates"], row["haystack_sessions"], strict=True),
                          key=lambda s: _session_time(s[0]))
        items = tuple(Item(i, date, dialogue(turns)) for i, (date, turns) in enumerate(sessions))
        kind = row["question_type"] + ("/abstention" if "_abs" in row["question_id"] else "")
        question = Question(row["question_id"], kind, row["question"], (str(row["answer"]),), len(items),
                            row.get("question_date"))
        yield Case("longmemeval", row["question_id"], items, (question,))


FACT = re.compile(r"^\s*(\d+)\.\s+(.+?)\s*$")


def memoryagentbench(path):
    for number, row in enumerate(source_rows(path)):
        items = tuple(Item(int(m[1]), None, m[2]) for line in row["context"].splitlines() if (m := FACT.match(line)))
        meta = row["metadata"]
        questions = tuple(Question(key, meta["source"], text, tuple(str(a) for a in answers if str(a).strip()),
                                   len(items))
                          for key, text, answers in zip(meta["qa_pair_ids"], row["questions"], row["answers"],
                                                        strict=True))
        yield Case("memoryagentbench", f"{meta['source']}/{number}", items, questions)


def minteval(path):
    split = path.stem.split("-")[0]
    for row in source_rows(path):
        items = tuple(Item(i, c.get("timestamp") or None, c["content"]) for i, c in enumerate(row["contexts"]))
        questions = tuple(Question(f"{split}/{row['id']}/{i}", f"{split}:{q['question_type']}", q["question"],
                                   (str(q["answer"]),), len(items)) for i, q in enumerate(row["questions"]))
        yield Case("minteval", f"{split}/{row['id']}", items, questions)


def _as_list(value):
    return value if isinstance(value, list) else [value] if value else []


def aliases(values):
    """AToKe aliases come as strings or nested lists of strings, some wrapped in <>."""
    out = []
    for v in _as_list(values):
        out += aliases(v) if isinstance(v, list) else [str(v).strip("<>")]
    return [a for a in out if a.strip()]


def atoke(path):
    """Every question sees the whole chain, so questions about earlier periods are asked after
    later updates. Row-level aliases are used only for single-edit chains: in multi-edit chains
    they pool the names of every club in the chain."""
    for row in source_rows(path):
        edits, history = _as_list(row["requested_rewrite"]), _as_list(row.get("history_evaluation"))
        if history and len(history) != len(edits):
            raise ValueError(f"unaligned edit chain in case {row['case_id']}")
        items, asked, previous = [], [], None
        single = len(edits) == 1
        case = f"{path.stem}/{row['case_id']}"
        for i, edit in enumerate(edits):
            old, new = edit["target_true"]["str"], edit["target_new"]["str"]
            past = history[i] if history else {}
            if old != previous and past.get("time_completion"):
                items.append(Item(len(items), None, f"{past['time_completion']} {old}."))
            items.append(Item(len(items), None, f"{edit['time_prompt'].format(edit['subject'])} {new}."))
            previous = new
            asked.append((f"{case}/{i}/updated", f"{path.stem}:updated", edit["evaluation"]["time_questions"],
                          (new, *(aliases(row.get("new_answer_alias")) if single else ()))))
            if past.get("time_questions"):
                asked.append((f"{case}/{i}/historical", f"{path.stem}:historical", past["time_questions"],
                              (old, *(aliases(row.get("answer_alias")) if single else ()))))
        questions = tuple(Question(qid, kind, text, answers, len(items)) for qid, kind, text, answers in asked)
        yield Case("atoke", case, tuple(items), questions)


LOADERS = {"memconflict": memconflict, "longmemeval": longmemeval, "memoryagentbench": memoryagentbench,
           "minteval": minteval, "atoke": atoke}
# Files read by default; MemoryAgentBench contributes only its Conflict Resolution split.
FILES = {"memoryagentbench": ("Conflict_Resolution",), "atoke": ("AToKe-SE", "AToKe-ME")}


def files(dataset, raw=ROOT / "data/raw"):
    lock = json.loads((ROOT / "configs/sources.lock.json").read_text())["datasets"][dataset]
    names = [f["name"] for f in lock["files"]]
    wanted = FILES.get(dataset)
    paths = [raw / dataset / n for n in names if not wanted or any(n.startswith(w) for w in wanted)]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{missing[0]} is missing. Run sh scripts/fetch_external.sh --datasets {dataset}")
    return paths


def sample(cases, *, max_cases=None, per_case=None, seed=911, max_item_chars=None):
    """A reproducible subset: `max_cases` cases, then at most `per_case` questions in each,
    drawn round-robin over question kinds so rare kinds stay in. Long items are cut to
    `max_item_chars` (the same cut for every method)."""
    rng = Random(seed)
    cases = list(cases)
    if max_cases is not None and max_cases < len(cases):
        keep = set(rng.sample(range(len(cases)), max_cases))
        cases = [c for i, c in enumerate(cases) if i in keep]
    out = []
    for case in cases:
        questions = list(case.questions)
        if per_case is not None and per_case < len(questions):
            by_kind = defaultdict(list)
            for q in questions:
                by_kind[q.kind].append(q)
            for group in by_kind.values():
                rng.shuffle(group)
            picked, kinds = [], sorted(by_kind)
            while len(picked) < per_case:
                for kind in kinds:
                    if by_kind[kind] and len(picked) < per_case:
                        picked.append(by_kind[kind].pop())
            order = {q.qid: i for i, q in enumerate(case.questions)}
            questions = sorted(picked, key=lambda q: order[q.qid])
        items = case.items
        if max_item_chars:
            items = tuple(replace(it, text=it.text[:max_item_chars]) for it in items)
        if questions:
            out.append(replace(case, items=items, questions=tuple(questions)))
    return out


def load(dataset, raw=ROOT / "data/raw", **options):
    cases = [case for path in files(dataset, raw) for case in LOADERS[dataset](path)]
    return sample(cases, **options)

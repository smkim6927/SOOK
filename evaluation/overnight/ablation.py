"""Visibility-safe, budget-matched temporal ablations with source-level provenance."""

from collections import defaultdict
import hashlib
import json
import re

from baselines import memory_qa as mq
from . import common as io
from .scoring import Equivalence, JUDGE, JUDGE_REV, score_batch

ARMS = ("append", "valid", "arrival_valid", "bitemporal", "source")
OPTIONAL = ("condition_only_added", "supersession_only_added")
LIMIT = 6000


def plan_units(case, count, size):
    # No extraction unit can straddle a question boundary. A future item therefore
    # cannot affect an earlier fact, even when the LLM misattributes a fact's item.
    start = 0
    for stop in sorted({q.visible for q in case.questions}):
        if not 0 <= stop <= len(case.items):
            raise ValueError("Invalid visibility cutoff")
        for unit in mq.units(case.items[start:stop], count, size):
            prompt = mq.extraction_prompt(unit)
            old_hash = hashlib.sha1(prompt.encode()).hexdigest()[:10]
            key = f"{case.case_id}/{unit[0][0].index}-{unit[-1][0].index}/{old_hash}"
            yield key, unit, prompt
        start = stop


def sourced_facts(raw, unit, uid):
    chunks = defaultdict(list)
    for item, text in unit:
        chunks[item.index].append(text)
    result = []
    for obj in re.findall(r"\{[^{}]*\}", raw):
        try:
            data = json.loads(obj)
            index = int(data["item"])
        except (TypeError, KeyError, ValueError):
            continue
        if index not in chunks:
            continue  # never use the old parser's fallback to the first item
        for fact in mq.parse_facts(obj, unit):
            result.append(
                {
                    **fact,
                    "id": f"{uid}:{len(result)}",
                    "source_id": f"{uid}/item{index}",
                    "source_text": "\n".join(chunks[index]),
                }
            )
    return result


def extract(case, generate, directory, budget, legacy, batch_size):
    units = list(plan_units(case, generate.count, budget["unit_tokens"]))
    plans = {uid: (unit, prompt) for uid, unit, prompt in units}
    if len(plans) != len(units):
        raise ValueError("Ambiguous extraction unit IDs")
    journal = directory / (io.digest(case.case_id) + ".jsonl")
    done = io.checkpoint(journal, plans.keys(), lambda r: r["unit"])
    todo = [k for k in plans if k not in done]
    for start in range(0, len(todo), batch_size):
        keys = todo[start : start + batch_size]
        fresh = [uid for uid in keys if uid not in legacy]
        before = generate.truncated
        outputs = generate([plans[k][1] for k in fresh], budget["extract_tokens"]) if fresh else []
        if generate.truncated != before:
            raise ValueError("Extraction prompt truncated")
        by_key = dict(zip(fresh, outputs, strict=True))
        rows = []
        for uid in keys:
            unit, prompt = plans[uid]
            raw = by_key[uid] if uid in by_key else legacy[uid]["output"]
            rows.append(
                {
                    "unit": uid,
                    "prompt_hash": io.digest(prompt),
                    "output": raw,
                    "source": "new" if uid in by_key else "validated_legacy",
                    "items": [i.index for i, _ in unit],
                    "output_tokens": generate.count(raw),
                }
            )
        io.append(journal, rows)
        done.update((r["unit"], r) for r in rows)
    facts = []
    for uid, unit, prompt in units:
        if done[uid]["prompt_hash"] != io.digest(prompt):
            raise ValueError(f"Extraction prompt changed: {uid}")
        facts.extend(sourced_facts(done[uid]["output"], unit, uid))
    return facts


def rank(facts, case, q):
    visible = {i.index for i in case.items[: q.visible]}
    ordered, next_fact = mq.annotate([f for f in facts if f["item"] in visible])
    scores = mq._bm25([mq.line(i, f, "mem_append") for i, f in enumerate(ordered)], q.text) if ordered else []
    ranking = sorted(range(len(ordered)), key=lambda i: (-scores[i], i))
    return ordered, next_fact, ranking, [float(scores[i]) for i in ranking]


def view(arm, q, ranked, generate, limit=LIMIT):
    ordered, next_fact, ranking, scores = ranked

    def render(memory):
        asked = f"The question is asked on {q.date}.\n" if q.date else ""
        return mq.ANSWER.format(
            note="Use the applicable facts in arrival order.", asked=asked, memory=memory, question=q.text
        )

    def count_input(prompt):
        return generate.count(
            generate.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )

    def line(i):
        f = ordered[i]
        basic = f"#{i} {mq.line(i, f, 'mem_append')}"
        if arm == "source":
            return basic + "\nSource: " + f["source_text"]
        if arm == "append":
            return basic
        if f["valid_from"] or f["valid_until"]:
            basic += f" | holds {f['valid_from'] or '?'} to {f['valid_until'] or 'open'}"
        if arm != "valid":
            arrival = f["date"] or f"item {f['item']}"
            basic += f" | arrived {arrival}"
        if arm in ("bitemporal", "condition_only_added") and f["condition"]:
            basic += f" | condition: {f['condition']}"
        if arm in ("bitemporal", "supersession_only_added") and i in next_fact:
            basic += f" | replaced by #{next_fact[i]}"
        return basic

    used = count_input(render(""))
    if used > limit:
        raise ValueError("Question alone exceeds the budget")
    selected, text = [], {}
    for i in ranking:
        text[i] = line(i)
        cost = generate.count(text[i] + "\n")
        if used + cost <= limit:
            selected.append(i)
            used += cost
    prompt = render("\n".join(text[i] for i in sorted(selected)))
    while count_input(prompt) > limit and selected:
        selected.pop()
        prompt = render("\n".join(text[i] for i in sorted(selected)))
    ids = [f["id"] for f in ordered]
    kept = sorted(selected)
    kept_sources = sorted({ordered[i]["source_id"] for i in kept})
    sources = {f["source_id"] for f in ordered}
    return prompt, {
        "ranked_fact_ids": [ids[i] for i in ranking],
        "ranking_scores": scores,
        "included_fact_ids": [ids[i] for i in kept],
        "evidence_ids": kept_sources,
        "source_ids_dropped": sorted(sources - set(kept_sources)),
        "fact_count": len(ids),
        "facts_dropped": len(ids) - len(kept),
        "budget_truncated": len(kept) < len(ids),
        "prompt_tokens": count_input(prompt),
        "prompt_hash": io.digest(prompt),
        "gold_evidence_loss": None,
    }


def run(args, generate=None):
    dataset = args.dataset
    cases, questions, source, old = io.archive_cases(args.archive, dataset)
    io.archived_rows(args.archive, dataset, "full", questions)
    legacy_file = args.archive / dataset / "extractions.jsonl"
    legacy = io.indexed(io.lines(legacy_file), lambda r: r["unit"]) if legacy_file.exists() else {}
    arms = ARMS + (OPTIONAL if args.extra_arms else ())
    root = args.output / "p1" / dataset
    with io.locked(root):
        conf = io.manifest(
            root,
            {
                **source,
                "arms": arms,
                "context_budget": LIMIT,
                "backend": args.backend,
                "budgets": old["budgets"],
                "legacy_sha256": io.file_hash(legacy_file) if legacy else None,
            },
        )
        journals = {arm: root / (arm + ".jsonl") for arm in arms}
        done = {arm: io.checkpoint(path, questions.keys()) for arm, path in journals.items()}
        if all(rows.keys() == questions.keys() for rows in done.values()):
            return conf
        if generate is None:
            from sook.llm import Generator

            generate = Generator(io.MODEL, io.REVISION, args.backend, seed=io.SEED)
        traces = root / "extractions"
        traces.mkdir(exist_ok=True)
        for case in cases:
            qs = [q for q in case.questions if any((case.case_id, q.qid) not in d for d in done.values())]
            if not qs:
                continue
            facts = extract(case, generate, traces, old["budgets"], legacy, args.batch_size)
            for q in qs:
                ranked = rank(facts, case, q)
                prompts, traces_by_arm = [], {}
                for arm in arms:
                    if (case.case_id, q.qid) in done[arm]:
                        continue
                    prompt, trace = view(arm, q, ranked, generate)
                    prompts.append(prompt)
                    traces_by_arm[arm] = trace
                before = generate.truncated
                replies = generate(prompts, old["budgets"]["answer_tokens"])
                if generate.truncated != before:
                    raise ValueError("Answer backend unexpectedly truncated a prompt")
                for (arm, trace), reply in zip(traces_by_arm.items(), replies, strict=True):
                    io.append(
                        journals[arm],
                        [
                            {
                                "family": case.case_id,
                                "query": q.qid,
                                "method": arm,
                                "prediction": reply,
                                "visible_items": q.visible,
                                **trace,
                            }
                        ],
                    )
        for path in journals.values():
            if io.checkpoint(path, questions.keys()).keys() != questions.keys():
                raise ValueError("Missing P1 predictions")
        return conf


def evaluate(args, judge=None):
    # New process: release the answer model before loading the semantic scorer.
    root = args.output / "p1" / args.dataset
    conf = io.read(root / "manifest.json")
    _, questions, source, _ = io.archive_cases(args.archive, args.dataset)
    if any(conf[k] != v for k, v in source.items() if k != "repository_sha"):
        raise ValueError("Prediction manifest differs from the source used for scoring")
    dest = root / "scores"
    summary = {}
    with io.locked(dest):
        io.manifest(
            dest,
            {
                **source,
                "predictions_config": conf["configuration_hash"],
                "judge": JUDGE,
                "judge_revision": JUDGE_REV,
                "judge_device": args.device,
            },
        )
        for arm in conf["arms"]:
            rows = io.indexed(io.lines(root / (arm + ".jsonl")))
            if rows.keys() != questions.keys():
                raise ValueError(f"Incomplete predictions for {arm}")
            path = dest / (arm + ".jsonl")
            done = io.checkpoint(path, rows.keys())
            todo = [
                {**questions[k], "dataset": args.dataset, "prediction": r["prediction"]}
                for k, r in rows.items()
                if k not in done
            ]
            from .scoring import deterministic

            for start in range(0, len(todo), args.batch_size):
                batch = todo[start : start + args.batch_size]
                if judge is None and any(deterministic(r)[0] is None for r in batch):
                    judge = Equivalence(args.device)
                io.append(path, score_batch(batch, judge))
            scored = io.checkpoint(path, rows.keys())
            if scored.keys() != rows.keys():
                raise ValueError("Incomplete P1 scores")
            from .stats import metrics

            summary[arm] = {
                **metrics(list(scored.values())),
                "facts_dropped": sum(r["facts_dropped"] for r in rows.values()),
                "budget_truncated_questions": sum(r["budget_truncated"] for r in rows.values()),
                "dropped_source_ids_total": sum(len(r["source_ids_dropped"]) for r in rows.values()),
                "backend_truncated_questions": 0,
                "gold_evidence_loss": None,
            }
        io.save(dest / "summary.json", summary)
    return summary

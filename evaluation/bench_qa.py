"""Public-benchmark QA: answer with each method, score the answers deterministically, summarize.

  python -m evaluation.bench_qa retrieve --dataset memconflict --model Qwen/Qwen3-8B --output RUN [sampling]
  python -m evaluation.bench_qa answer  --dataset memconflict --model Qwen/Qwen3-8B --output RUN [sampling]
  python -m evaluation.bench_qa score   --runs RUN
  python -m evaluation.bench_qa summary --runs RUN > results.md
  python -m evaluation.bench_qa judge   --runs RUN --model Qwen/Qwen3-14B   (optional, auxiliary only)
  python -m evaluation.bench_qa inspect --dataset minteval    (first raw row, if a loader fails)

`answer` writes RUN/<dataset>/<method>/predictions.jsonl (one row per question, with the case as
`family` so evaluation/compare.py can compare methods case by case) and settings.json (what the
answers depend on; a later run recomputes only when the question IDs or these settings change).
Fact extraction is cached in RUN/<dataset>/extractions.jsonl; extraction units never cross a
question's visibility boundary, so no answer can draw on items its question cannot see.
`retrieve` scores every chunk for every question with a dense embedder (BGE-M3) into
RUN/<dataset>/dense_retrieval.json, which `answer` reads for rag_dense.

Scoring is deterministic (`score`): `match` (a normalized reference inside the answer), `exact`
(normalized exact match) and `f1` (best token F1 over references). These are what the summary
reports and compares. An LLM judge is not part of the evaluation; `judge` remains only as an
auxiliary check, kept in judge-<model>.jsonl beside the predictions and never mixed into them.
Embedding, answering and judging are separate runs so that two models never share the GPU.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from random import Random
import re
import time

from baselines import memory_qa as mq
from benchmarks.qa import LOADERS, load
from evaluation.compare import compare
from sook.tracking import log_scores, progress, tracking

JUDGE = """Decide whether a response answers a question correctly, given the reference answer.
Say yes if the response gives the reference answer or an equivalent one; extra correct detail is fine.
Say no if it gives a different answer, only part of what the reference requires, or says it does not know
while the reference gives an answer. If the reference says the information is inconsistent or the question
cannot be answered, say yes only if the response says so as well (and names the correct value when the
reference does).

Question: {question}
Reference answer: {answer}
Response: {response}

Answer yes or no."""
# Defaults sized for one A100 40GB in a few hours with vLLM (see experiments/benchmarks.md).
DEFAULTS = {
    "memconflict": dict(max_cases=30, per_case=15),
    "longmemeval": dict(max_cases=120, stratify_cases=True),
    "memoryagentbench": dict(case_filter=r"_(6k|32k)/"),
    "minteval": dict(max_cases=60, per_case=10, max_item_chars=4000),
    "atoke": dict(max_cases=300),
}


def norm(text):
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", re.sub(r"[^\w\s]", " ", str(text).lower())).split())


def matches(prediction, answers):
    pred = norm(prediction)
    return any(a and (a in pred or a == pred) for a in map(norm, answers))


def exact(prediction, answers):
    pred = norm(prediction)
    return any(a and a == pred for a in map(norm, answers))


def token_f1(prediction, answers):
    """Best SQuAD-style token F1 over the references."""
    pred, best = norm(prediction).split(), 0.
    for gold in (norm(a).split() for a in answers):
        common = sum((Counter(pred) & Counter(gold)).values())
        if common:
            precision, recall = common / len(pred), common / len(gold)
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


SCORES = ("match", "exact", "f1")


def deterministic(prediction, answers):
    return {"match": matches(prediction, answers), "exact": exact(prediction, answers),
            "f1": token_f1(prediction, answers)}


def select_cases(dataset, args):
    options = {**DEFAULTS[dataset], **{k: v for k, v in vars(args).items()
                                       if k in ("max_cases", "per_case", "max_item_chars") and v is not None}}
    case_filter = args.case_filter or options.pop("case_filter", None)
    options.pop("case_filter", None)
    stratify = options.pop("stratify_cases", False)
    max_cases = options.pop("max_cases", None)
    cases = load(dataset, seed=args.seed, **options)
    if case_filter:
        cases = [c for c in cases if re.search(case_filter, c.case_id)]
    if max_cases is not None and max_cases < len(cases):
        rng = Random(f"{dataset}/{args.seed}")
        if stratify:  # one question per case: draw cases round-robin over question kinds
            by_kind = defaultdict(list)
            for c in cases:
                by_kind[c.questions[0].kind].append(c)
            for group in by_kind.values():
                rng.shuffle(group)
            picked = []
            while len(picked) < max_cases and any(by_kind.values()):
                for kind in sorted(by_kind):
                    if by_kind[kind] and len(picked) < max_cases:
                        picked.append(by_kind[kind].pop())
            keep = {c.case_id for c in picked}
        else:
            keep = set(rng.sample([c.case_id for c in cases], max_cases))
        cases = [c for c in cases if c.case_id in keep]
    return cases


def extract(cases, generate, args, cache_path, label="extract"):
    """Facts per case, read once per extraction unit and cached across runs."""
    cache = {}
    if cache_path.exists():
        for row in map(json.loads, cache_path.read_text(encoding="utf-8").splitlines()):
            cache[row["unit"]] = row
    todo = []
    plan = {}
    for case in cases:
        plan[case.case_id] = []
        start = 0
        # Causal extraction: units stop at every question's visibility boundary, so a fact of item i
        # is never read together with items a question seeing item i cannot see.
        for end in sorted({q.visible for q in case.questions}):
            for unit in mq.units(case.items[start:end], generate.count, args.unit_tokens):
                text = mq.extraction_prompt(unit)
                uid = (f"{case.case_id}/{unit[0][0].index}-{unit[-1][0].index}/"
                       f"{hashlib.sha1(text.encode()).hexdigest()[:10]}")
                plan[case.case_id].append((uid, unit))
                if uid not in cache:
                    todo.append((uid, unit, text))
            start = max(start, end)
    with cache_path.open("a", encoding="utf-8") as out, progress(len(todo), label, "unit") as bar:
        for start in range(0, len(todo), 256):  # cached every 256 units, so a stopped run resumes
            batch = todo[start:start + 256]
            for (uid, unit, _), output in zip(batch, generate([t for _, _, t in batch], args.extract_tokens, bar=bar),
                                              strict=True):
                row = {"unit": uid, "output": output, "facts": mq.parse_facts(output, unit)}
                cache[uid] = row
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
    return {cid: [f for uid, _ in units for f in cache[uid]["facts"]] for cid, units in plan.items()}


def _key(case, question):
    return f"{case.case_id}\t{question.qid}"


def _sha(text):
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def settings(args, method, dense=None):
    """What a method's answers depend on besides the questions themselves."""
    budget = {"full": args.context_tokens, "rag": args.rag_tokens, "rag_dense": args.rag_tokens}.get(
        method, args.memory_tokens)
    out = {"model": args.model, "revision": args.revision, "method": method, "budget": budget,
           "answer_tokens": args.answer_tokens, "prompts": _sha(mq.ANSWER + json.dumps(mq.NOTES, sort_keys=True))}
    if method in mq.MEMORIES:
        out.update(unit_tokens=args.unit_tokens, extract_tokens=args.extract_tokens, extract_prompt=_sha(mq.EXTRACT),
                   extraction="causal")
    if method == "rag_dense" and dense:
        out["embedder"] = [dense.get("embedder"), dense.get("commit")]
    return out


def finished(path, keys, wanted):
    """Predictions exist for exactly these question IDs and were made with these settings."""
    if not path.exists():
        return False
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if sorted(f"{r['family']}\t{r['query']}" for r in rows) != sorted(keys):
        return False
    recorded = path.with_name("settings.json")
    if not recorded.exists():  # written before settings were recorded: kept, and said so
        print(f"{path.parent}: kept predictions without a settings record (question IDs match)", flush=True)
        return True
    return json.loads(recorded.read_text()) == wanted


def retrieve(args, embed=None, count=None):
    """Dense retrieval scores for rag_dense: one per chunk of the items each question can see."""
    for dataset in args.dataset:
        cases = select_cases(dataset, args)
        path = args.output / dataset / "dense_retrieval.json"
        keys = {_key(c, q) for c in cases for q in c.questions}
        if path.exists() and keys <= json.loads(path.read_text())["scores"].keys():
            continue
        if embed is None:
            from sook.llm import Embedder
            embed = Embedder(args.embedder, args.embedder_revision)
        if count is None:  # chunks are cut with the answer model's tokenizer, as in `answer`
            from functools import lru_cache
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
            count = lru_cache(maxsize=500_000)(lambda t: len(tokenizer.encode(t, add_special_tokens=False)))
        pieces = {c.case_id: mq.chunks(tuple(c.items[:max(q.visible for q in c.questions)]), count, mq.CHUNK)
                  for c in cases}
        texts = [text for c in cases for _, text in pieces[c.case_id]]
        with progress(len(texts) + sum(len(c.questions) for c in cases), f"{dataset} embed", "text") as bar:
            vectors = embed(texts, bar=bar)
            queries = embed([q.text for c in cases for q in c.questions], bar=bar)
        scores, start, n = {}, 0, 0
        for c in cases:
            block = vectors[start:start + len(pieces[c.case_id])]
            start += len(pieces[c.case_id])
            for q in c.questions:
                seen = {item.index for item in c.items[:q.visible]}
                visible = sum(item.index in seen for item, _ in pieces[c.case_id])  # a prefix of the chunks
                scores[_key(c, q)] = [round(float(x), 5) for x in block[:visible] @ queries[n]]
                n += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"embedder": getattr(embed, "name", None), "commit": getattr(embed, "commit", None),
                                    "chunks": start, "scores": scores}) + "\n", encoding="utf-8")
        print(f"{dataset}: dense scores for {len(scores)} questions over {start} chunks", flush=True)


def answer(args, generate=None):
    tag = args.output.name
    for dataset in args.dataset:
        cases = select_cases(dataset, args)
        out = args.output / dataset
        out.mkdir(parents=True, exist_ok=True)
        questions = [(c, q) for c in cases for q in c.questions]
        dense_path = out / "dense_retrieval.json"
        dense = json.loads(dense_path.read_text()) if dense_path.exists() else None
        keys = [_key(c, q) for c, q in questions]
        todo = []
        for method in args.methods:
            if finished(out / method / "predictions.jsonl", keys, settings(args, method, dense)):
                continue
            if method == "rag_dense" and not (dense and set(keys) <= dense["scores"].keys()):
                print(f"{dataset}: skipping rag_dense; run `retrieve` with the same options first", flush=True)
                continue
            todo.append(method)
        print(f"{dataset}: {len(cases)} cases, {len(questions)} questions; to answer: {', '.join(todo) or 'nothing'}",
              flush=True)
        if not todo:
            continue
        if generate is None:
            from sook.llm import Generator
            generate = Generator(args.model, args.revision, args.backend, args.max_model_len)
        # A rerun computes only missing methods, so keep what earlier runs recorded (facts, truncation).
        previous = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
        config = {**previous, "dataset": dataset, "model": args.model, "revision": args.revision,
                  "commit": getattr(generate, "commit", None), "backend": getattr(generate, "backend", None),
                  "cases": len(cases), "questions": len(questions), "seed": args.seed,
                  "sampling": {**DEFAULTS[dataset], **{k: getattr(args, k) for k in
                               ("max_cases", "per_case", "max_item_chars", "case_filter") if getattr(args, k)}},
                  "budgets": {k: getattr(args, k) for k in ("context_tokens", "rag_tokens", "memory_tokens",
                                                            "unit_tokens", "answer_tokens", "extract_tokens")},
                  "kinds": dict(sorted(_count(q.kind for _, q in questions).items()))}
        if dense:
            config["dense"] = {k: dense[k] for k in ("embedder", "commit", "chunks")}
        with tracking(f"{tag}/{dataset}/answer", out, {**config, "methods": todo},
                      group=f"bench-{tag}", job_type="answer") as run:
            facts = None
            if any(m in mq.MEMORIES for m in todo):
                started = time.time()
                facts = extract(cases, generate, args, out / "extractions.jsonl", f"{dataset} extract")
                config["facts"] = sum(map(len, facts.values()))
                if run is not None:
                    run.log({"extract/minutes": (time.time() - started) / 60, "extract/facts": config["facts"]})
            with progress(len(questions) * len(todo), f"{dataset} answers", "answer") as bar:
                for method in todo:
                    if bar is not None:
                        bar.set_postfix(method=method)
                    started = time.time()
                    prompts = []
                    for case, q in questions:
                        if method == "full":
                            prompts.append(mq.full_context(case, q, generate.count, args.context_tokens))
                        elif method == "rag":
                            prompts.append(mq.rag(case, q, generate.count, args.rag_tokens))
                        elif method == "rag_dense":
                            prompts.append(mq.rag(case, q, generate.count, args.rag_tokens,
                                                  scores=dense["scores"][_key(case, q)]))
                        else:
                            prompts.append(mq.memory_view(facts[case.case_id], case, q, method, generate.count,
                                                          args.memory_tokens))
                    before = getattr(generate, "truncated", 0)
                    replies = generate(prompts, args.answer_tokens, bar=bar)
                    if not isinstance(config.get("truncated_prompts"), dict):  # older runs stored one total
                        earlier = config.pop("truncated_prompts", None)
                        config["truncated_prompts"] = {} if earlier is None else {"earlier": earlier}
                    config["truncated_prompts"][method] = getattr(generate, "truncated", 0) - before
                    rows = [{"dataset": dataset, "method": method, "family": case.case_id, "query": q.qid,
                             "kind": q.kind, "question": q.text, "date": q.date, "gold": list(q.answers),
                             "prediction": reply, "prompt_tokens": generate.count(p),
                             **deterministic(reply, q.answers), "factor": None}
                            for (case, q), p, reply in zip(questions, prompts, replies, strict=True)]
                    path = out / method / "predictions.jsonl"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
                    path.with_name("settings.json").write_text(
                        json.dumps(settings(args, method, dense), indent=2) + "\n", encoding="utf-8")
                    if run is not None:  # aggregates only: no benchmark text leaves the machine
                        run.log({f"{method}/minutes": (time.time() - started) / 60,
                                 f"{method}/match": sum(r["match"] for r in rows) / len(rows),
                                 f"{method}/prompt_tokens": sum(r["prompt_tokens"] for r in rows) / len(rows),
                                 f"{method}/truncated": config["truncated_prompts"][method]})
        (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def _count(values):
    counts = defaultdict(int)
    for v in values:
        counts[v] += 1
    return counts


def case_interval(rows, field, draws=10_000, seed=911):
    """95% interval of the question-weighted mean of `field`, resampling whole cases."""
    by_case = defaultdict(list)
    for r in rows:
        by_case[r["family"]].append(float(r[field]))
    cases = list(by_case.values())
    rng = Random(seed)
    sampled = sorted(sum(map(sum, s)) / sum(map(len, s))
                     for s in (rng.choices(cases, k=len(cases)) for _ in range(draws)))
    return [sampled[int(.025 * draws)], sampled[int(.975 * draws) - 1]]


def summarize(rows, fields=SCORES):
    result = {"questions": len(rows), "cases": len({r["family"] for r in rows})}
    for field in fields:
        total = sum(float(r[field]) for r in rows)
        result[field] = {"hits": total, "n": len(rows), "rate": total / len(rows), "ci95": case_interval(rows, field)}
    kinds = defaultdict(list)
    for r in rows:
        kinds[r["kind"]].append(r)
    result["by_kind"] = {k: {"n": len(v), **{f: sum(float(r[f]) for r in v) / len(v) for f in fields}}
                         for k, v in sorted(kinds.items())}
    return result


def _slug(model):
    return re.sub(r"[^A-Za-z0-9._-]", "-", model)


def _write_rows(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def score(args):
    """Deterministic scores for every predictions file (also moves verdicts of the earlier judge-based
    pipeline out of the prediction rows into judge-<model>.jsonl)."""
    tag = args.runs.name
    with tracking(f"{tag}/score", args.runs, {"scorer": "deterministic"}, group=f"bench-{tag}",
                  job_type="score") as run:
        for path in sorted(args.runs.rglob("predictions.jsonl")):
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            old = path.with_name("metrics.json")
            if any("judge" in r for r in rows):
                judged_by = json.loads(old.read_text()).get("judge_model", "unknown") if old.exists() else "unknown"
                verdicts = [{"family": r["family"], "query": r["query"], "judge": r["judge"]} for r in rows]
                _write_rows(path.with_name(f"judge-{_slug(judged_by)}.jsonl"), verdicts)
                path.with_name(f"metrics-judge-{_slug(judged_by)}.json").write_text(json.dumps(
                    {"judge_model": judged_by, **summarize(rows, ("judge",))}, indent=2) + "\n", encoding="utf-8")
            for r in rows:
                r.pop("judge", None)
                r.pop("evidence_correct", None)
                r.update(deterministic(r["prediction"], r["gold"]))
            _write_rows(path, rows)
            metrics = {"dataset": rows[0]["dataset"], "method": rows[0]["method"], "scorer": "deterministic",
                       **summarize(rows)}
            old.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            log_scores(run, f"{metrics['dataset']}/{metrics['method']}",
                       {f: {k: metrics[f][k] for k in ("hits", "n", "rate")} for f in SCORES})
            print(f"{metrics['dataset']}/{metrics['method']}: match {metrics['match']['rate']:.3f}, "
                  f"exact {metrics['exact']['rate']:.3f}, f1 {metrics['f1']['rate']:.3f}", flush=True)


def judge(args, generate=None):
    """Auxiliary LLM verdicts (not part of the evaluation), one file per judge model."""
    name = _slug(args.model)
    todo = []
    for path in sorted(args.runs.rglob("predictions.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        out = path.with_name(f"judge-{name}.jsonl")
        done = {(v["family"], v["query"]) for v in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
        if done != {(r["family"], r["query"]) for r in rows}:
            todo.append((path, rows))
    if not todo:
        print("judge: nothing to do", flush=True)
        return
    if generate is None:
        from sook.llm import Generator
        generate = Generator(args.model, args.revision, args.backend, args.max_model_len)
    tag = args.runs.name
    with tracking(f"{tag}/judge-{name}", args.runs, {"judge_model": args.model, "files": len(todo)},
                  group=f"bench-{tag}", job_type="judge") as run, \
            progress(sum(len(rows) for _, rows in todo), f"judge {name}", "answer") as bar:
        for path, rows in todo:
            if bar is not None:
                bar.set_postfix(file=f"{rows[0]['dataset']}/{rows[0]['method']}")
            prompts = [JUDGE.format(question=r["question"], answer=" / ".join(r["gold"]), response=r["prediction"])
                       for r in rows]
            verdicts = [{"family": r["family"], "query": r["query"], "judge": v.strip().lower().startswith("yes")}
                        for r, v in zip(rows, generate(prompts, 4, bar=bar), strict=True)]
            _write_rows(path.with_name(f"judge-{name}.jsonl"), verdicts)
            judged = [{**r, "judge": v["judge"]} for r, v in zip(rows, verdicts, strict=True)]
            metrics = {"judge_model": args.model, "judge_commit": getattr(generate, "commit", None),
                       **summarize(judged, ("judge",))}
            path.with_name(f"metrics-judge-{name}.json").write_text(json.dumps(metrics, indent=2) + "\n",
                                                                     encoding="utf-8")
            log_scores(run, f"{rows[0]['dataset']}/{rows[0]['method']}/judge-{name}",
                       {"judge": {k: metrics["judge"][k] for k in ("hits", "n", "rate")}})


COLUMNS = {
    "results": ["dataset", "method", "match", "match_ci_low", "match_ci_high", "exact", "f1", "questions", "cases"],
    "by_kind": ["dataset", "method", "kind", "n", "match", "exact", "f1"],
    "comparisons": ["dataset", "versus", "delta", "ci_low", "ci_high", "sign_flip_p", "cases_better", "cases_worse"],
    "judge_auxiliary": ["dataset", "method", "judge_model", "judge", "judge_ci_low", "judge_ci_high"],
}


def summary(args):
    tables = {name: [] for name in COLUMNS}
    print("# Public-benchmark results\n")
    print("Scores are deterministic (no LLM judge): `match` = normalized reference contained in the answer, "
          "`exact` = normalized exact match, `f1` = best token F1. Intervals resample whole cases.\n")
    for dataset_dir in sorted(p for p in args.runs.iterdir() if p.is_dir() and p.name in LOADERS):
        dataset = dataset_dir.name
        config = json.loads((dataset_dir / "config.json").read_text()) if (dataset_dir / "config.json").exists() else {}
        metrics = {p.parent.name: json.loads(p.read_text()) for p in dataset_dir.glob("*/metrics.json")}
        stale = sorted(m for m, v in metrics.items() if v.get("scorer") != "deterministic")
        if stale:
            raise SystemExit(f"{dataset}: {', '.join(stale)} not scored yet: run `bench_qa score --runs {args.runs}`")
        if not metrics:
            continue
        print(f"## {dataset}\n")
        print(f"model {config.get('model')} ({config.get('commit')}), {config.get('cases')} cases, "
              f"{config.get('questions')} questions, sampling {json.dumps(config.get('sampling'))}, "
              f"truncated prompts {config.get('truncated_prompts')}\n")
        first = next(iter(metrics.values()))
        kinds = sorted({k for m in metrics.values() for k in m["by_kind"]})
        print("| method | match [95% CI, by case] | exact | f1 | "
              + " | ".join(f"{k} (n={first['by_kind'].get(k, {}).get('n', '?')})" for k in kinds) + " |")
        print("|---" * (4 + len(kinds)) + "|")
        order = [m for m in mq.METHODS if m in metrics]
        for method in order:
            m = metrics[method]
            j = m["match"]
            print(f"| {method} | {j['rate']:.3f} [{j['ci95'][0]:.3f}, {j['ci95'][1]:.3f}] | {m['exact']['rate']:.3f} | "
                  f"{m['f1']['rate']:.3f} | "
                  + " | ".join(f"{m['by_kind'][k]['match']:.3f}" if k in m["by_kind"] else "–" for k in kinds) + " |")
            tables["results"].append([dataset, method, j["rate"], *j["ci95"], m["exact"]["rate"], m["f1"]["rate"],
                                      m["questions"], m["cases"]])
            tables["by_kind"] += [[dataset, method, k, v["n"], v["match"], v["exact"], v["f1"]]
                                  for k, v in m["by_kind"].items()]
        if "mem_bitemporal" in metrics:
            print("\nmem_bitemporal minus each method, `match` per case (sign-flip over cases):\n")
            ours = (dataset_dir / "mem_bitemporal/predictions.jsonl", "mem_bitemporal")
            for method in order:
                if method != "mem_bitemporal":
                    r = compare(ours, (dataset_dir / method / "predictions.jsonl", method), field="match")
                    print(f"- vs {method}: {r['delta']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}], "
                          f"p={r['sign_flip_p']:.2g}, {r['a_better']}/{r['b_better']} cases better/worse")
                    tables["comparisons"].append([dataset, method, r["delta"], *r["ci95"], r["sign_flip_p"],
                                                  r["a_better"], r["b_better"]])
        judged = sorted(dataset_dir.glob("*/metrics-judge-*.json"))
        if judged:
            print("\nAuxiliary only (not used for conclusions): LLM judge verdicts.\n")
            for p in judged:
                m = json.loads(p.read_text())
                j = m["judge"]
                print(f"- {p.parent.name}, judge {m['judge_model']}: {j['rate']:.3f} [{j['ci95'][0]:.3f}, {j['ci95'][1]:.3f}]")
                tables["judge_auxiliary"].append([dataset, p.parent.name, m["judge_model"], j["rate"], *j["ci95"]])
        print()
    tag = args.runs.name
    # One results run per model, updated in place by later summaries (same id).
    with tracking(f"{tag}/results", args.runs, {"runs": str(args.runs), "scorer": "deterministic"},
                  group=f"bench-{tag}", job_type="results",
                  id="results-" + re.sub(r"[^A-Za-z0-9_-]", "-", tag), resume="allow") as run:
        if run is not None and tables["results"]:
            import wandb
            run.log({name: wandb.Table(columns=COLUMNS[name], data=rows) for name, rows in tables.items()})
            run.summary.update({f"{d}/{m}/match": rate for d, m, rate, *_ in tables["results"]})


def shape(value, depth=0):
    """A value's structure with long strings cut, for fixing a loader against an unseen schema."""
    if depth > 4:
        return "..."
    if isinstance(value, dict):
        return {k: shape(v, depth + 1) for k, v in list(value.items())[:20]}
    if isinstance(value, list):
        return [shape(value[0], depth + 1), f"... {len(value)} items"] if value else []
    return value[:120] if isinstance(value, str) else value


def inspect(args):
    from benchmarks.adapters.native import source_rows
    from benchmarks.qa import files
    for path in files(args.dataset[0]):
        print(path.name, json.dumps(shape(next(iter(source_rows(path)))), indent=1, ensure_ascii=False, default=str))


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("--model", default="Qwen/Qwen3-8B")
    model.add_argument("--revision")
    model.add_argument("--backend", choices=("auto", "vllm", "hf"), default="auto")
    model.add_argument("--max-model-len", type=int, default=32768)
    sampling = argparse.ArgumentParser(add_help=False)
    sampling.add_argument("--dataset", nargs="+", choices=list(LOADERS), required=True)
    sampling.add_argument("--output", type=Path, required=True)
    sampling.add_argument("--max-cases", type=int)
    sampling.add_argument("--per-case", type=int)
    sampling.add_argument("--max-item-chars", type=int)
    sampling.add_argument("--case-filter", help="regular expression on case IDs")
    sampling.add_argument("--seed", type=int, default=911)
    r = commands.add_parser("retrieve", parents=[model, sampling])
    r.add_argument("--embedder", default="BAAI/bge-m3")
    r.add_argument("--embedder-revision")
    a = commands.add_parser("answer", parents=[model, sampling])
    a.add_argument("--methods", nargs="+", choices=mq.METHODS, default=list(mq.METHODS))
    a.add_argument("--context-tokens", type=int, default=28000)
    a.add_argument("--rag-tokens", type=int, default=6000)
    a.add_argument("--memory-tokens", type=int, default=12000)
    a.add_argument("--unit-tokens", type=int, default=3000)
    a.add_argument("--answer-tokens", type=int, default=96)
    a.add_argument("--extract-tokens", type=int, default=1024)
    a.add_argument("--budget", type=int, help="one budget for full, rag and memory prompts (equal-budget runs)")
    c = commands.add_parser("score", help="deterministic scores (match, exact, f1) for every predictions file")
    c.add_argument("--runs", type=Path, required=True)
    j = commands.add_parser("judge", parents=[model], help="auxiliary LLM verdicts, not part of the evaluation")
    j.add_argument("--runs", type=Path, required=True)
    s = commands.add_parser("summary")
    s.add_argument("--runs", type=Path, required=True)
    i = commands.add_parser("inspect", help="print the first raw row of each file of a dataset")
    i.add_argument("--dataset", nargs=1, choices=list(LOADERS), required=True)
    args, unknown = parser.parse_known_args(argv)
    if unknown and args.command != "retrieve":  # retrieve ignores answer-only options passed in EXTRA
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    if getattr(args, "budget", None):
        args.context_tokens = args.rag_tokens = args.memory_tokens = args.budget
    return args


def main(argv=None):
    args = parse(argv)
    {"retrieve": retrieve, "answer": answer, "score": score, "judge": judge, "summary": summary,
     "inspect": inspect}[args.command](args)


if __name__ == "__main__":
    main()

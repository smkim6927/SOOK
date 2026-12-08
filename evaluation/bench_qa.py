"""Public-benchmark QA: answer with each method, score the answers deterministically, summarize.

  python -m evaluation.bench_qa retrieve --dataset memconflict --model Qwen/Qwen3-8B --output RUN [sampling]
  python -m evaluation.bench_qa answer  --dataset memconflict --model Qwen/Qwen3-8B --output RUN [sampling]
  python -m evaluation.bench_qa score   --runs RUN [--output SCORED] [--equivalence bem|none]
  python -m evaluation.bench_qa summary --runs SCORED > results.md
  python -m evaluation.bench_qa judge   --runs RUN --model Qwen/Qwen3-14B   (optional, auxiliary only)
  python -m evaluation.bench_qa inspect --dataset minteval    (first raw row, if a loader fails)

`answer` writes RUN/<dataset>/<method>/predictions.jsonl (one row per question, with the case as
`family` so evaluation/compare.py can compare methods case by case) and settings.json (what the
answers depend on; a later run recomputes only when the question IDs or these settings change).
Fact extraction is cached in RUN/<dataset>/extractions.jsonl; extraction units never cross a
question's visibility boundary, so no answer can draw on items its question cannot see.
`retrieve` scores every chunk for every question with a dense embedder (BGE-M3) into
RUN/<dataset>/dense_retrieval.json, which `answer` reads for rag_dense.

`score` never modifies RUN: it writes SCORED/<dataset>/<method>/{scores.jsonl, metrics.json} and
SCORED/scorer_config.json (scorer version, repository commit, source file hashes). Answer
correctness comes from the dataset-aware rules in evaluation/overnight/scoring.py (refusals,
labelled abstention items, AToKe entity aliases, MemConflict designated values and yes/no,
MINTEval integers, exact matches); what those rules cannot decide goes to a pinned BEM answer-
equivalence classifier (`--equivalence bem`, a BERT model, not an LLM) or stays undecided
(`--equivalence none`, reported as coverage). Abstention is scored separately for answerable and
labelled-unanswerable questions, and AToKe historical/updated/paired accuracy is reported. The
string scores `match` (reference tokens contained, not negated or hedged), `exact` and `f1` are
auxiliary. Evidence accuracy is not available for this QA (no gold evidence ids): N/A, never
copied from answer correctness. An LLM judge is not part of the evaluation; `judge` writes
auxiliary verdicts to its own folder.
Embedding, answering and judging are separate runs so that two models never share the GPU.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from random import Random
import re
import subprocess
import time
import unicodedata

from baselines import memory_qa as mq
from benchmarks.qa import LOADERS, load
from evaluation.compare import compare, holm, noninferior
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


TOKEN = re.compile(r"[+-]?\d+(?:[.,:/]\d+)*%?|[^\W_]+(?:'[^\W_]+)?")
ARTICLES = {"a", "an", "the"}
NEGATION = {"not", "no", "never", "neither", "nor", "without", "cannot", "can't", "isn't", "wasn't", "aren't",
            "weren't", "don't", "doesn't", "didn't", "won't"}


def tokens(text):
    """Lower-cased word and number tokens; signs, decimals and separators stay inside numbers."""
    text = unicodedata.normalize("NFKC", str(text)).casefold().replace("\u2019", "'")
    return [t for t in TOKEN.findall(text) if t not in ARTICLES]


def matches(prediction, answers):
    """A reference's tokens appear contiguously in the answer, not right after a negation and not
    next to "or" (so "100" does not match "10", "not Paris" or "2020 or 2021" does not count)."""
    pred = tokens(prediction)
    for gold in map(tokens, answers):
        n = len(gold)
        for i in range(len(pred) - n + 1) if n else ():
            if pred[i:i + n] == gold and not NEGATION & set(pred[max(0, i - 3):i]) \
                    and "or" not in pred[max(0, i - 1):i] + pred[i + n:i + n + 1]:
                return True
    return False


def exact(prediction, answers):
    pred = tokens(prediction)
    return any(gold and gold == pred for gold in map(tokens, answers))


def token_f1(prediction, answers):
    """Best SQuAD-style token F1 over the references."""
    pred, best = tokens(prediction), 0.
    for gold in map(tokens, answers):
        common = sum((Counter(pred) & Counter(gold)).values())
        if common:
            precision, recall = common / len(pred), common / len(gold)
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


SCORES = ("match", "exact", "f1")
SCORER = "qa-v3"  # bump when a rule changes: scores of different versions never share a folder or run


def string_scores(prediction, answers):
    return {"match": matches(prediction, answers), "exact": exact(prediction, answers),
            "f1": token_f1(prediction, answers)}


def repo_commit():
    root = Path(__file__).resolve().parents[1]
    try:
        sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                                        text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return sha + ("+dirty" if dirty else "")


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
                  "commit": getattr(generate, "commit", None),  # the model revision, kept for older readers
                  "model_commit": getattr(generate, "commit", None), "repo_commit": repo_commit(),
                  "backend": getattr(generate, "backend", None),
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
                             **string_scores(reply, q.answers), "factor": None}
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


def answer_scores(rows, judge=None):
    """Per question: answer correctness (rule, or BEM when `judge` is given, else None), abstention
    flags, a reference fingerprint for paired comparisons, and the auxiliary string scores."""
    from evaluation.overnight import scoring
    if judge is not None:
        out = scoring.score_batch(rows, judge)
    else:
        out = []
        for r in rows:
            correct, rule = scoring.deterministic(r)
            out.append({"family": r["family"], "query": r["query"], "kind": r["kind"], "answer_correct": correct,
                        "evidence_correct": None, "rule": rule if correct is not None else "undecided",
                        "answerable": not scoring.unanswerable(r),
                        "explicit_abstention": scoring.abstains(r["prediction"])})
    for o, r in zip(out, rows, strict=True):
        o.update(dataset=r["dataset"], method=r["method"], gold_hash=_sha(json.dumps([r.get("question"), r["gold"]])),
                 **string_scores(r["prediction"], r["gold"]))
    return out


def answer_metrics(rows):
    from evaluation.overnight import stats
    decided = [r for r in rows if r["answer_correct"] is not None]
    try:
        groups = stats.metrics(decided)
    except ValueError:  # an AToKe pair with an undecided half: report everything but pairs
        groups = stats.metrics([r for r in decided if not r["kind"].startswith("AToKe-")])
    return {"coverage": len(decided) / len(rows), "answer": groups, "evidence_accuracy": None}


def score(args, judge=None):
    """Score every predictions file under --runs into a separate folder (inputs are never changed)."""
    out = args.output or args.runs.parent / f"{args.runs.name}-scored-{SCORER}-{args.equivalence}"
    if out.resolve() == args.runs.resolve():
        raise SystemExit("scores must go to a folder other than the predictions")
    from evaluation.overnight import scoring
    sources = {}
    config = {"scorer": SCORER, "equivalence": args.equivalence, "repo_commit": repo_commit(),
              "source_runs": str(args.runs.resolve()),
              **({"judge": scoring.JUDGE, "judge_revision": scoring.JUDGE_REV} if args.equivalence == "bem" else {})}
    with tracking(f"{out.name}/score", out, config, group=f"bench-{args.runs.name}", job_type="score") as run:
        for path in sorted(args.runs.rglob("predictions.jsonl")):
            rel = path.parent.relative_to(args.runs)
            dest = out / rel
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            sources[str(rel)] = digest
            if (dest / "metrics.json").exists() and json.loads((dest / "metrics.json").read_text()).get(
                    "source_sha256") == digest:
                continue
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            if args.equivalence == "bem" and judge is None and any(scoring.deterministic(r)[0] is None for r in rows):
                judge = scoring.Equivalence(args.device)
            scored = answer_scores(rows, judge if args.equivalence == "bem" else None)
            dest.mkdir(parents=True, exist_ok=True)
            _write_rows(dest / "scores.jsonl", scored)
            metrics = {"dataset": rows[0]["dataset"], "method": rows[0]["method"], "scorer": SCORER,
                       "equivalence": args.equivalence, "source_sha256": digest, **answer_metrics(scored),
                       "strings": summarize(scored)}
            (dest / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            if (path.parent.parent / "config.json").exists():
                (dest.parent / "config.json").write_text((path.parent.parent / "config.json").read_text())
            a = metrics["answer"]["all"]
            log_scores(run, str(rel), {"answer": {"hits": a["hits"], "n": a["n"], "rate": a["rate"]}})
            print(f"{rel}: answer {a['rate']:.3f} (coverage {metrics['coverage']:.2f}), "
                  f"match {metrics['strings']['match']['rate']:.3f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scorer_config.json").write_text(json.dumps({**config, "sources_sha256": sources}, indent=2) + "\n")
    return out


def judge(args, generate=None):
    """Auxiliary LLM verdicts (not part of the evaluation), in their own folder per judge model."""
    name = _slug(args.model)
    out = args.output or args.runs.parent / f"{args.runs.name}-judge-{name}"
    todo = []
    for path in sorted(args.runs.rglob("predictions.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        dest = out / path.parent.relative_to(args.runs) / "judge.jsonl"
        done = {(v["family"], v["query"]) for v in map(json.loads, dest.read_text().splitlines())} if dest.exists() else set()
        if done != {(r["family"], r["query"]) for r in rows}:
            todo.append((dest, rows))
    if not todo:
        print("judge: nothing to do", flush=True)
        return
    if generate is None:
        from sook.llm import Generator
        generate = Generator(args.model, args.revision, args.backend, args.max_model_len)
    with tracking(f"{out.name}/judge", out, {"judge_model": args.model, "files": len(todo)},
                  group=f"bench-{args.runs.name}", job_type="judge") as run, \
            progress(sum(len(rows) for _, rows in todo), f"judge {name}", "answer") as bar:
        for dest, rows in todo:
            prompts = [JUDGE.format(question=r["question"], answer=" / ".join(r["gold"]), response=r["prediction"])
                       for r in rows]
            verdicts = [{"family": r["family"], "query": r["query"], "kind": r["kind"],
                         "judge": v.strip().lower().startswith("yes")}
                        for r, v in zip(rows, generate(prompts, 4, bar=bar), strict=True)]
            dest.parent.mkdir(parents=True, exist_ok=True)
            _write_rows(dest, verdicts)
            metrics = {"judge_model": args.model, "judge_commit": getattr(generate, "commit", None),
                       **summarize(verdicts, ("judge",))}
            (dest.parent / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            log_scores(run, f"{rows[0]['dataset']}/{rows[0]['method']}",
                       {"judge": {k: metrics["judge"][k] for k in ("hits", "n", "rate")}})


COLUMNS = {
    "results": ["dataset", "method", "answer", "answer_ci_low", "answer_ci_high", "coverage", "answerable",
                "false_abstention", "correct_abstention", "historical", "updated", "paired_temporal",
                "match", "exact", "f1", "questions", "cases"],
    "by_kind": ["dataset", "method", "kind", "n", "answer", "match"],
    "comparisons": ["dataset", "versus", "field", "delta_macro", "ci_low", "ci_high", "delta_micro",
                    "micro_ci_low", "micro_ci_high", "sign_flip_p", "holm_p", "noninferior_5pp",
                    "cases_better", "cases_worse"],
}
ESTIMANDS = ("answer", "answerable", "answerable/explicit_abstention_rate", "abstention", "historical", "updated",
             "paired_temporal")


def _rate(groups, name):
    g = groups.get(name)
    return None if not g or g.get("rate") is None else g["rate"]


def _fmt(value):
    return "N/A" if value is None else f"{value:.3f}"


def summary(args):
    """Tables from a scored folder (see `score`). Question-micro rates with case-bootstrap intervals;
    method contrasts give both the case-macro delta (sign-flip tested, Holm-adjusted over every
    contrast in the report) and the question-micro delta."""
    config = json.loads((args.runs / "scorer_config.json").read_text())
    tables = {name: [] for name in COLUMNS}
    contrasts = []
    print("# Public-benchmark results\n")
    print(f"Scorer {config['scorer']} (equivalence: {config['equivalence']}), repository {config['repo_commit']}. "
          "`answer` = answer correctness by dataset rules (and the BEM classifier where rules cannot decide), "
          "question-micro with a 95% case bootstrap; `coverage` = share decided. False abstention = refusals on "
          "answerable questions; correct abstention = accuracy on labelled unanswerable questions. "
          "match/exact/f1 are auxiliary string scores. Evidence accuracy: N/A (no gold evidence ids).\n")
    for dataset_dir in sorted(p for p in args.runs.iterdir() if p.is_dir() and p.name in LOADERS):
        dataset = dataset_dir.name
        run_config = json.loads((dataset_dir / "config.json").read_text()) if (dataset_dir / "config.json").exists() else {}
        metrics = {p.parent.name: json.loads(p.read_text()) for p in dataset_dir.glob("*/metrics.json")}
        if not metrics:
            continue
        stale = sorted(m for m, v in metrics.items() if v.get("scorer") != config["scorer"])
        if stale:
            raise SystemExit(f"{dataset}: {', '.join(stale)} scored by another scorer version")
        print(f"## {dataset}\n")
        print(f"model {run_config.get('model')} (model revision {run_config.get('model_commit', run_config.get('commit'))}, "
              f"repository {run_config.get('repo_commit', 'not recorded')}), {run_config.get('cases')} cases, "
              f"{run_config.get('questions')} questions, sampling {json.dumps(run_config.get('sampling'))}\n")
        order = [m for m in mq.METHODS if m in metrics]
        print("| method | answer [95% CI] | coverage | answerable | false abstention | correct abstention | "
              "historical | updated | paired | match | exact | f1 |")
        print("|---" * 12 + "|")
        for method in order:
            m = metrics[method]
            g = m["answer"]
            a = g["all"]
            row = [_rate(g, name) for name in ESTIMANDS[1:]]
            print(f"| {method} | {a['rate']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] | {m['coverage']:.2f} | "
                  + " | ".join(map(_fmt, row)) + " | "
                  + " | ".join(f"{m['strings'][f]['rate']:.3f}" for f in SCORES) + " |")
            tables["results"].append([dataset, method, a["rate"], *a["ci95"], m["coverage"], *row,
                                      *(m["strings"][f]["rate"] for f in SCORES), m["strings"]["questions"],
                                      m["strings"]["cases"]])
            tables["by_kind"] += [[dataset, method, k[5:], v["n"], v["rate"], m["strings"]["by_kind"].get(k[5:], {}).get("match")]
                                  for k, v in g.items() if k.startswith("kind/")]
        if "mem_bitemporal" in metrics:
            field = "answer_correct" if all(metrics[m]["coverage"] == 1 for m in order) else "match"
            ours = (dataset_dir / "mem_bitemporal/scores.jsonl", "mem_bitemporal")
            for method in order:
                if method != "mem_bitemporal":
                    r = compare(ours, (dataset_dir / method / "scores.jsonl", method), field=field)
                    contrasts.append((dataset, method, field, r))
        print()
    adjusted = holm({(d, m): r["sign_flip_p"] for d, m, _, r in contrasts})
    if contrasts:
        print("## mem_bitemporal minus each method\n")
        print(f"{len(contrasts)} contrasts, Holm-adjusted together. Macro = mean of per-case differences (tested); "
              "micro = pooled question difference. Non-inferiority (H2, vs mem_latest): lower macro bound > −0.05.\n")
        print("| dataset | versus | field | macro Δ [95% CI] | micro Δ [95% CI] | sign-flip p | Holm p | cases +/− |")
        print("|---|---|---|---|---|---|---|---|")
    for d, m, field, r in contrasts:
        ni = noninferior(r, .05) if m == "mem_latest" else None
        print(f"| {d} | {m} | {field} | {r['delta']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | "
              f"{r['delta_micro']:+.3f} [{r['ci95_micro'][0]:+.3f}, {r['ci95_micro'][1]:+.3f}] | "
              f"{r['sign_flip_p']:.2g} | {adjusted[d, m]:.2g} | {r['a_better']}/{r['b_better']}"
              + ("" if ni is None else f" (non-inferior at 5pp: {'yes' if ni else 'no'})") + " |")
        tables["comparisons"].append([d, m, field, r["delta"], *r["ci95"], r["delta_micro"], *r["ci95_micro"],
                                      r["sign_flip_p"], adjusted[d, m], ni, r["a_better"], r["b_better"]])
    # One results run per scored folder: its name carries the scorer version and equivalence mode.
    with tracking(f"{args.runs.name}/results", args.runs, config, group=f"bench-{args.runs.name}", job_type="results",
                  id="results-" + _sha(str(args.runs.resolve()) + config["scorer"]), resume="allow") as run:
        if run is not None and tables["results"]:
            import wandb
            run.log({name: wandb.Table(columns=COLUMNS[name], data=rows) for name, rows in tables.items()})
            run.summary.update({f"{d}/{m}/answer": rate for d, m, rate, *_ in tables["results"]})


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
    c = commands.add_parser("score", help="answer correctness and string scores into a separate folder")
    c.add_argument("--runs", type=Path, required=True)
    c.add_argument("--output", type=Path, help="default: <runs>-scored-<scorer>-<equivalence> beside the runs")
    c.add_argument("--equivalence", choices=("bem", "none"), default="bem",
                   help="what rules cannot decide: the pinned BEM classifier, or leave undecided")
    c.add_argument("--device", default="cpu")
    j = commands.add_parser("judge", parents=[model], help="auxiliary LLM verdicts, not part of the evaluation")
    j.add_argument("--runs", type=Path, required=True)
    j.add_argument("--output", type=Path)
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

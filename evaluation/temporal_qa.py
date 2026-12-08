"""Temporal QA with an open LLM, scored deterministically (no judge): TGQA and CoTempQA.

  python -m evaluation.temporal_qa --dataset tgqa cotempqa --model Qwen/Qwen3-8B --output RUN [--limit N]

TGQA (sxiong/TGQA, config TGQA_TGR, test; MIT) gives a story and a question; CoTempQA
(Warrieryes/CotempQA, its single split is the evaluation set) gives dated facts and a question
that may have several answers. The model answers with the entity or date only, several answers
separated by " | ". Scores: `exact` (normalized exact match against any reference), `f1` (best
token F1), and for questions with several references `set_exact` / `set_f1` over the answer set
(the delimiter is fixed, unlike CoTempQA's own scorer, which splits on the bare word "and").
Writes RUN/<dataset>/predictions.jsonl and metrics.json with intervals that resample families
(TGQA: the story; CoTempQA: the subject index). Needs Hugging Face access (the A100 machine).
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from evaluation.bench_qa import case_interval, exact, norm, token_f1

PROMPT = """{context}

Question: {question}
Answer with the entity, date or value only, no explanation. If several answers are correct, list all of them separated by " | "."""


def tgqa(limit=None):
    from datasets import load_dataset
    rows = load_dataset("sxiong/TGQA", "TGQA_TGR", split="test")
    for r in rows.select(range(min(limit, len(rows)))) if limit else rows:
        yield {"id": r["id"], "family": r["id"].split("_")[0], "kind": f"q{r['Q-Type']}",
               "context": r["story"], "question": r["question"], "answers": [a for a in r["answer"] if a]}


def cotempqa(limit=None):
    from datasets import load_dataset
    rows = load_dataset("Warrieryes/CotempQA", split="train")
    for n, r in enumerate(rows.select(range(min(limit, len(rows)))) if limit else rows):
        yield {"id": f"{n}", "family": f"{r['triple_element']}/{r['index']}", "kind": r["triple_element"],
               "context": "\n".join(r["facts"]), "question": r["question"], "answers": [a for a in r["answer"] if a]}


LOADERS = {"tgqa": tgqa, "cotempqa": cotempqa}


def answer_set(text):
    return {norm(a) for a in text.split("|") if norm(a)}


def score(prediction, answers):
    out = {"exact": exact(prediction, answers), "f1": token_f1(prediction, answers)}
    if len(answers) > 1:
        pred, gold = answer_set(prediction), {norm(a) for a in answers if norm(a)}
        common = len(pred & gold)
        out["set_exact"] = pred == gold
        out["set_f1"] = 2 * common / (len(pred) + len(gold)) if common else 0.
    return out


def summarize(rows):
    result = {"questions": len(rows), "families": len({r["family"] for r in rows})}
    for field in ("exact", "f1", "set_exact", "set_f1"):
        subset = [r for r in rows if field in r]
        if subset:
            result[field] = {"n": len(subset), "rate": sum(float(r[field]) for r in subset) / len(subset),
                             "ci95": case_interval(subset, field)}
    kinds = defaultdict(list)
    for r in rows:
        kinds[r["kind"]].append(r)
    result["by_kind"] = {k: {"n": len(v), "exact": sum(r["exact"] for r in v) / len(v)} for k, v in sorted(kinds.items())}
    return result


def run(args, generate=None):
    if generate is None:
        from sook.llm import Generator
        generate = Generator(args.model, args.revision, args.backend, args.max_model_len)
    for dataset in args.dataset:
        items = list(LOADERS[dataset](args.limit))
        replies = generate([PROMPT.format(context=i["context"], question=i["question"]) for i in items], args.answer_tokens)
        rows = [{"dataset": dataset, "model": args.model, "query": i["id"], "family": i["family"], "kind": i["kind"],
                 "gold": i["answers"], "prediction": reply, **score(reply, i["answers"])}
                for i, reply in zip(items, replies, strict=True)]
        out = args.output / dataset
        out.mkdir(parents=True, exist_ok=True)
        (out / "predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                               encoding="utf-8")
        metrics = {"dataset": dataset, "model": args.model, "commit": getattr(generate, "commit", None), **summarize(rows)}
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"{dataset}: exact {metrics['exact']['rate']:.3f}, f1 {metrics['f1']['rate']:.3f}"
              + (f", set_exact {metrics['set_exact']['rate']:.3f}" if "set_exact" in metrics else ""), flush=True)


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", nargs="+", choices=list(LOADERS), default=list(LOADERS))
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--revision")
    parser.add_argument("--backend", choices=("auto", "vllm", "hf"), default="auto")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--answer-tokens", type=int, default=64)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse())

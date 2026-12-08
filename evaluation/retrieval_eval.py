"""Retrieval baselines over a BEIR-layout dataset (corpus.jsonl, queries.jsonl, qrels/<split>.tsv),
scored deterministically against the qrels.

  python -m evaluation.retrieval_eval --data DIR --split test --methods bm25 bge-m3 qwen3-emb-0.6b \
      --output OUT [--date-filter]

Methods: `bm25` (word tokens), `bge-m3` ([CLS] pooling), `qwen3-emb-0.6b|4b|8b` (last-token
pooling, instruction before queries only, as on the model cards). `--date-filter` adds a
`<method>+date` run ranked only over documents whose validity interval contains the date in the
query metadata (R4 "dense + date filtering"); with `--observed-field` it also excludes documents
recorded after the query's observation date (as-known). Documents listed in a query's
`metadata.excluded` (TEMPO's negative_ids) are never ranked for it. Writes OUT/<method>/run.json (top 100 per
query), per_query.jsonl (with the query's family) and metrics.json (means with 95% intervals that
resample whole families).
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from evaluation.bench_qa import case_interval
from evaluation.retrieval_metrics import aggregate, per_query, read_qrels

EMBEDDERS = {
    "bge-m3": ("BAAI/bge-m3", "cls"),
    "qwen3-emb-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "last"),
    "qwen3-emb-4b": ("Qwen/Qwen3-Embedding-4B", "last"),
    "qwen3-emb-8b": ("Qwen/Qwen3-Embedding-8B", "last"),
}
INSTRUCTION = "Given a question, retrieve the passage that answers it"
WORD = re.compile(r"\w+")
TOP = 100


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def doc_text(doc):
    return f"{doc.get('title', '')}\n{doc['text']}".strip()


def top(ids, scores):
    """The TOP best documents, ties broken by id; masked documents (-inf) never appear."""
    k = min(TOP, len(ids))
    best = np.argpartition(-scores, k - 1)[:k] if k else []
    ranked = sorted((i for i in best if scores[i] > -np.inf), key=lambda i: (-scores[i], ids[i]))
    return {ids[i]: float(scores[i]) for i in ranked}


class Masks:
    """Per-query document masks for the date filter. ISO dates compare correctly as strings."""

    def __init__(self, corpus, ids, args):
        meta = [corpus[i].get("metadata", {}) for i in ids]
        self.start = np.array([m.get(args.from_field) or "" for m in meta])
        self.end = np.array([m.get(args.until_field) or "9999-12-31" for m in meta])
        self.recorded = np.array([m.get(args.recorded_field) or "" for m in meta])
        self.args = args

    def __call__(self, query):
        m = query.get("metadata", {})
        date = m.get(self.args.date_field)
        mask = np.ones(len(self.start), dtype=bool)
        if date:
            mask &= (self.start <= date) & (self.end > date)
        observed = m.get(self.args.observed_field) if self.args.observed_field else None
        if observed:
            mask &= self.recorded <= observed
        return mask


def scores(method, corpus, ids, queries, instruction=INSTRUCTION, embed=None):
    """Yield (query, score vector over ids)."""
    if method == "bm25":
        from rank_bm25 import BM25Okapi
        index = BM25Okapi([WORD.findall(doc_text(corpus[i]).lower()) for i in ids])
        for q in queries:
            yield q, np.asarray(index.get_scores(WORD.findall(q["text"].lower())), dtype=float)
        return
    model, pooling = EMBEDDERS[method]
    if embed is None:
        from sook.llm import Embedder
        embed = Embedder(model, pooling=pooling)
    prefix = f"Instruct: {instruction}\nQuery:" if pooling == "last" else ""
    docs = embed([doc_text(corpus[i]) for i in ids])
    for start in range(0, len(queries), 256):
        batch = queries[start:start + 256]
        for q, row in zip(batch, (embed([prefix + q["text"] for q in batch]) @ docs.T).numpy(), strict=True):
            yield q, row.astype(float)


def evaluate(run, qrels, queries, output, ks=(1, 5, 10), group=None):
    """`group` maps a document to its group (e.g. the article of an article version); then
    `group@1` says whether the top document is in a relevant group, which separates finding the
    article from choosing its version (success@1)."""
    rows = per_query(qrels, run, ks)
    if group:
        for qid, row in rows.items():
            first = next(iter(run.get(qid, {})), None)
            row["group@1"] = float(first is not None and group.get(first) in {group.get(d) for d in qrels[qid]})
    family = {q["_id"]: q.get("metadata", {}).get("family", q["_id"]) for q in queries}
    output.mkdir(parents=True, exist_ok=True)
    (output / "run.json").write_text(json.dumps(run), encoding="utf-8")
    lines = [{"query": qid, "family": family.get(qid, qid), **r} for qid, r in rows.items()]
    (output / "per_query.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    metrics = aggregate(rows)
    metrics["ci95"] = {k: case_interval(lines, k) for k in metrics if k != "queries"}
    metrics["families"] = len({r["family"] for r in lines})
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--methods", nargs="+", default=["bm25", "bge-m3"], choices=["bm25", *EMBEDDERS])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--instruction", default=INSTRUCTION)
    parser.add_argument("--date-filter", action="store_true")
    parser.add_argument("--date-field", default="date")
    parser.add_argument("--from-field", default="effective_from")
    parser.add_argument("--until-field", default="effective_until")
    parser.add_argument("--observed-field")
    parser.add_argument("--recorded-field", default="promulgated")
    parser.add_argument("--group-field", help="document metadata field naming its group, e.g. cid (article)")
    return parser.parse_args(argv)


def main(argv=None, embed=None):
    args = parse(argv)
    corpus = {d["_id"]: d for d in jsonl(args.data / "corpus.jsonl")}
    ids = sorted(corpus)
    qrels = read_qrels(args.data / "qrels" / f"{args.split}.tsv")
    queries = [q for q in jsonl(args.data / "queries.jsonl") if q["_id"] in qrels]
    masks = Masks(corpus, ids, args) if args.date_filter else None
    position = {doc: i for i, doc in enumerate(ids)}

    def allowed(q):
        mask = np.ones(len(ids), dtype=bool)
        mask[[position[d] for d in q.get("metadata", {}).get("excluded", []) if d in position]] = False
        return mask

    results = {}
    for method in args.methods:
        runs = {method: {}, **({f"{method}+date": {}} if masks else {})}
        for q, s in scores(method, corpus, ids, queries, args.instruction, embed):
            keep = allowed(q)
            runs[method][q["_id"]] = top(ids, np.where(keep, s, -np.inf))
            if masks:
                runs[f"{method}+date"][q["_id"]] = top(ids, np.where(keep & masks(q), s, -np.inf))
        group = {d: corpus[d].get("metadata", {}).get(args.group_field) for d in ids} if args.group_field else None
        for name, run in runs.items():
            results[name] = evaluate(run, qrels, queries, args.output / name, group=group)
            print(f"{name}: " + ", ".join(f"{k} {v:.3f}" for k, v in results[name].items()
                                          if k in ("success@1", "group@1", "recall@10", "ndcg@10")), flush=True)
    return results


if __name__ == "__main__":
    main()

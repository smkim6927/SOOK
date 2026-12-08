"""Deterministic retrieval metrics from qrels (BEIR layout), no judge involved.

  python -m evaluation.retrieval_metrics --qrels DATA/qrels/test.tsv --run RUN.json [--k 1 5 10]

A run maps query id -> {document id: score}. Ties are broken by document id so results do not
depend on dictionary order. nDCG uses graded relevance with the log2 discount (as in TREC/BEIR).
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path


def read_qrels(path):
    qrels = defaultdict(dict)
    with Path(path).open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels[row["query-id"]][row["corpus-id"]] = int(row["score"])
    return dict(qrels)


def ranking(scores, k=None):
    ranked = sorted(scores, key=lambda doc: (-scores[doc], doc))
    return ranked if k is None else ranked[:k]


def per_query(qrels, run, ks=(1, 5, 10)):
    """Metrics per query; a query missing from the run scores 0 (it retrieved nothing)."""
    out = {}
    for qid, relevant in qrels.items():
        ranked = ranking(run.get(qid, {}), max(ks))
        row = {}
        for k in ks:
            top = ranked[:k]
            hits = [doc for doc in top if doc in relevant]
            row[f"recall@{k}"] = len(hits) / len(relevant)
            row[f"success@{k}"] = float(bool(hits))
            dcg = sum(relevant.get(doc, 0) / math.log2(i + 2) for i, doc in enumerate(top))
            ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(relevant.values(), reverse=True)[:k]))
            row[f"ndcg@{k}"] = dcg / ideal
        first = next((i for i, doc in enumerate(ranked) if doc in relevant), None)
        row[f"mrr@{max(ks)}"] = 0. if first is None else 1 / (first + 1)
        out[qid] = row
    return out


def aggregate(rows):
    if not rows:
        return {}
    names = next(iter(rows.values())).keys()
    return {name: sum(r[name] for r in rows.values()) / len(rows) for name in names} | {"queries": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--qrels", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    args = parser.parse_args()
    print(json.dumps(aggregate(per_query(read_qrels(args.qrels), json.loads(args.run.read_text()), args.k)),
                     indent=2))


if __name__ == "__main__":
    main()

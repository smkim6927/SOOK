"""CPU session-BM25 diagnostic on original LongMemEval-S question and dialogue text."""
import argparse
from collections import Counter
import json
from pathlib import Path

from benchmarks.adapters.native import source_rows
from evaluation.metrics import rate


def rank_sessions(question, sessions):
    from rank_bm25 import BM25Okapi
    # Match upstream's user-turn session documents and literal-space tokenization.
    docs = [" ".join(t["content"] for t in session if t["role"] == "user").split(" ")
            for session in sessions]
    scores = BM25Okapi(docs).get_scores(question.split(" "))
    # Equal scores follow input order. Metadata, dates, gold tags and IDs are never scored.
    return sorted(range(len(sessions)), key=lambda i: -scores[i])


def run(rows, output):
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    results = []
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as writer:
        for row in rows:
            counts["source_rows"] += 1
            if "_abs" in row["question_id"]:
                counts["abstention"] += 1
                continue
            gold = {i for i, session in enumerate(row["haystack_sessions"])
                    if any(t["role"] == "user" and t.get("has_answer") for t in session)}
            if not gold:
                counts["without_user_turn_evidence"] += 1
                continue
            ranking = rank_sessions(row["question"], row["haystack_sessions"])
            hits = {}
            for k in (1, 5, 10):
                top = set(ranking[:k])
                hits[f"recall_any@{k}"] = bool(top & gold)
                hits[f"recall_all@{k}"] = gold <= top
            results.append(hits)
            writer.write(json.dumps({"question_id": row["question_id"],
                                     "question_type": row["question_type"],
                                     "selected_positions": ranking[:10],
                                     "gold_positions": sorted(gold), **hits}) + "\n")
    if not results:
        raise ValueError("no questions with user evidence in this file")
    summary = {"scope": "LongMemEval-S session retrieval, user turns",
               **counts, "evaluated": len(results),
               "metrics": {key: rate(r[key] for r in results) for key in results[0]}}
    text = json.dumps(summary, indent=2)
    (output / "metrics.json").write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/longmemeval/longmemeval_s_cleaned.json"))
    parser.add_argument("--output", type=Path, default=Path("experiments/runs/starter/longmemeval_retrieval"))
    args = parser.parse_args()
    run(source_rows(args.data), args.output)


if __name__ == "__main__":
    main()

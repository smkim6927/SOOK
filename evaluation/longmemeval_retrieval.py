"""CPU session-BM25 diagnostic on original LongMemEval-S question and dialogue text."""
import argparse
from collections import Counter
import json
from pathlib import Path

from benchmarks.adapters.native import source_rows
from sook.tracking import advance, log_scores, progress, reporting_interval, tracking

DATA = Path("data/raw/longmemeval/longmemeval_s_cleaned.json")


def rank_sessions(question, sessions):
    from rank_bm25 import BM25Okapi
    # Match upstream's user-turn session documents and literal-space tokenization.
    docs = [" ".join(t["content"] for t in session if t["role"] == "user").split(" ")
            for session in sessions]
    scores = BM25Okapi(docs).get_scores(question.split(" "))
    # Equal scores follow input order. Metadata, dates, gold tags and IDs are never scored.
    return sorted(range(len(sessions)), key=lambda i: -scores[i])


def score_question(row):
    if "_abs" in row["question_id"]:
        return "abstention", None
    sessions = row["haystack_sessions"]
    gold = {i for i, session in enumerate(sessions)
            if any(t["role"] == "user" and t.get("has_answer") for t in session)}
    if not gold:
        return "without_user_turn_evidence", None
    ranking = rank_sessions(row["question"], sessions)
    hits = {}
    for k in (1, 5, 10):
        top = set(ranking[:k])
        hits[f"recall_any@{k}"] = bool(top & gold)
        hits[f"recall_all@{k}"] = gold <= top
    prediction = {"question_id": row["question_id"], "question_type": row["question_type"],
                  "selected_positions": ranking[:10], "gold_positions": sorted(gold), **hits}
    return prediction, hits


def run(rows, output, total=None, tracker=None):
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    hits = Counter()
    evaluated = 0
    interval = reporting_interval()

    def metrics():
        return {k: {"hits": h, "n": evaluated, "rate": h / evaluated} for k, h in hits.items()}

    def log():
        log_scores(tracker, "bm25", metrics(), **counts, evaluated=evaluated)

    if tracker is not None:
        tracker.define_metric("bm25/*", step_metric="bm25/source_rows")
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as writer, \
            progress(total, "LongMemEval-S BM25", "question") as bar:
        for row in rows:
            counts["source_rows"] += 1
            prediction, row_hits = score_question(row)
            if row_hits is None:
                counts[prediction] += 1
            else:
                hits.update({key: int(hit) for key, hit in row_hits.items()})
                evaluated += 1
                writer.write(json.dumps(prediction) + "\n")
            advance(bar, evaluated=evaluated)
            if counts["source_rows"] == 1 or counts["source_rows"] % interval == 0:
                log()
    if not evaluated:
        raise ValueError("no questions with user evidence in this file")
    if counts["source_rows"] > 1 and counts["source_rows"] % interval:
        log()
    summary = {"scope": "LongMemEval-S session retrieval, user turns",
               **counts, "evaluated": evaluated, "metrics": metrics()}
    text = json.dumps(summary, indent=2)
    (output / "metrics.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path("experiments/runs/starter/longmemeval_retrieval"))
    parser.add_argument("--total", type=int, help="source question count for custom progress display")
    args = parser.parse_args()
    total = args.total
    if total is None and args.data.resolve() == DATA.resolve():
        total = 500  # size of the pinned LongMemEval-S cleaned release
    with tracking("longmemeval-s-bm25", args.output, {"data": str(args.data), "method": "bm25"}) as tracker:
        run(source_rows(args.data), args.output, total, tracker)


if __name__ == "__main__":
    main()

from benchmarks.adapters.native import NativeQA


def questions(row):
    n = len(row["haystack_sessions"])
    if len(row["haystack_dates"]) != n or len(row["haystack_session_ids"]) != n:
        raise ValueError(f"misaligned LongMemEval sessions for {row['question_id']}")
    yield NativeQA(row["question_id"], row["question_type"], row["question"], row["answer"], n)

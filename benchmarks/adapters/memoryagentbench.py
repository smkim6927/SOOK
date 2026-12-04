from benchmarks.adapters.native import NativeQA


def questions(row):
    meta = row["metadata"]
    for key, text, answer in zip(meta["qa_pair_ids"], row["questions"], row["answers"], strict=True):
        yield NativeQA(key, meta["source"], text, answer, 1)

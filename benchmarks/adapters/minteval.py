from benchmarks.adapters.native import NativeQA


def questions(row):
    for i, q in enumerate(row["questions"]):
        yield NativeQA(f"{row['id']}/{i}", q["question_type"], q["question"], q["answer"],
                       len(row["contexts"]))

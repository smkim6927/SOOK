from benchmarks.adapters.native import NativeQA


def questions(row):
    for count, session in enumerate(row["Full_Session_Chain"], 1):
        for q in session["Session_Questions"]:
            key = f"{row['ID']}/{session['Session_ID']}/{q['question_id']}"
            yield NativeQA(key, q["conflict_type"], q["question"], q["answer"], count)

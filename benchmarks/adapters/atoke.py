from benchmarks.adapters.native import NativeQA


def questions(row):
    edits = row["requested_rewrite"]
    if isinstance(edits, dict):
        edits = [edits]
    history = row.get("history_evaluation", [])
    if isinstance(history, dict):
        history = [history]
    if history and len(history) != len(edits):
        raise ValueError(f"unaligned edit chain in case {row['case_id']}")
    for i, edit in enumerate(edits):
        # Use the author's temporally qualified question for each edit step.
        for phase, prompt, answer in (
            ("updated", edit["evaluation"], edit["target_new"]["str"]),
            ("historical", history[i] if history else {}, edit["target_true"]["str"]),
        ):
            if prompt:
                yield NativeQA(f"{row['case_id']}/{i}/{phase}", phase, prompt["time_questions"], answer)

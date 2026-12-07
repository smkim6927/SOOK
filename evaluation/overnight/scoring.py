"""Independent answer equivalence and strict deterministic shortcuts for the archived English QA."""

from collections import defaultdict
from datetime import datetime
import re
import unicodedata

from . import common as io

JUDGE = "kortukov/answer-equivalence-bem"
JUDGE_REV = "b7216e6d26bbe6e7a8da2bec5b00043930ec55ae"
# Whole responses or an explicit final answer only. Quoting a refusal is not refusing.
REFUSAL = re.compile(
    r"(?:(?:i |you |we )?(?:do not|don't) know(?: the answer)?|unknown|not enough information|"
    r"insufficient information|cannot be determined|the memory does not tell|"
    r"the memory does not provide enough information to (?:answer(?: the question)?|determine the answer))",
    re.I,
)
NONANSWER = re.compile(
    r"(?:the (?:provided )?(?:memory|context|information) (?:does not|doesn't) "
    r"(?:provide|tell|specify|mention|contain|indicate) [^.!?;]+|"
    r"[^.!?;]+ (?:is|was) not (?:provided|mentioned|specified) in the (?:memory|context))",
    re.I,
)
EMPTY = {"", "na", "n/a"}
INTEGER = re.compile(r"[+-]?\d+")


def normalize(text):
    # Keep signs, currency, operators, decimal points and word boundaries meaningful.
    text = unicodedata.normalize("NFKC", text).strip().casefold().replace("’", "'")
    return " ".join(text.split()).rstrip(".!").strip()


def final_answer(text):
    parts = re.split(r"(?:^|\n)\s*(?:final answer|answer)\s*:\s*", text, flags=re.I)
    return parts[-1].strip()


def abstains(text):
    answer = normalize(final_answer(text))
    no_substantive_clause = not re.search(r"[,;]|\b(?:but|however|although|instead|yet)\b", answer)
    if REFUSAL.fullmatch(answer) or (no_substantive_clause and NONANSWER.fullmatch(answer)) or answer in EMPTY:
        return True
    return bool(
        re.search(r"(?:^|[.!?]\s+)(?:therefore,?\s+)?(?:i |you |we )?(?:do not|don't) know\.?$", answer, re.I)
    )


def unanswerable(row):
    return row["dataset"] == "longmemeval" and row["kind"].endswith("/abstention")


# Static-conflict references can contain both an authoritative value and a foil.
# Project only an explicitly designated target, and only for a direct value question.
TARGET = re.compile(
    r"\bcorrect [^.;:]{1,70}? is\s*:?\s*(.+?)"
    r"(?=;|[.]\s+(?:another|other|one|the|a|some|records|sources)\b|"
    r"\s+[—–]\s+|,?\s+(?:although|though|but|while|whereas|despite)\b|\.$|$)",
    re.I,
)
DATE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December) \d{1,2}, \d{4})\b",
    re.I,
)


def references(row):
    if row["kind"] != "static_conflict" or re.search(r"conflict|disagree|inconsisten", row["question"], re.I):
        return row["gold"]
    match = TARGET.search(row["gold"][0])
    return [match[1].strip()] if match else row["gold"]


def dates(text):
    found = []
    for match in DATE.finditer(text):
        value = match[0]
        try:
            date = datetime.strptime(value, "%Y-%m-%d" if value[0].isdigit() else "%B %d, %Y").date()
        except ValueError:
            continue
        found.append(date)
    return found


def deterministic(row):
    prediction = final_answer(row["prediction"])
    if normalize(prediction) in EMPTY:
        return False, "empty_or_placeholder"
    if abstains(prediction):
        # A refusal on a labelled abstention item is valid unless it asserts a conflicting answer.
        if not unanswerable(row) or REFUSAL.fullmatch(normalize(prediction)):
            return unanswerable(row), "refusal"
    targets = references(row)
    answers = {normalize(a) for a in targets if a.strip()}
    if (
        targets != row["gold"]
        and DATE.fullmatch(targets[0])
        and not re.search(r"\b(?:not|or|maybe|possibly|perhaps|wrong|incorrect)\b", prediction, re.I)
    ):
        wanted, given = dates(targets[0]), dates(prediction)
        if len(wanted) == len(given) == 1:
            return wanted == given, "designated_date"
    if normalize(prediction) in answers:
        return True, "exact"
    if unanswerable(row) and not re.search(
        r"\b(?:not|never|no|unknown|unclear|insufficient|cannot|couldn't|didn't|wasn't|instead|rather)\b",
        normalize(prediction),
    ):
        return False, "substantive_on_unanswerable"
    if row["dataset"] == "memconflict" and answers in ({"yes"}, {"no"}):
        if re.search(
            r"\b(?:did not change|has not changed|remained unchanged|hasn't changed|didn't change)\b",
            prediction,
            re.I,
        ) and not re.search(r"\b(?:but|while|although|however)\b", prediction, re.I):
            return "no" in answers, "binary"
        polarity = re.match(r"^(yes|no)(?:$|[,.!\s])", normalize(prediction))
        if polarity and not re.search(r"\b(?:but|however|actually|instead)\b", prediction, re.I):
            return polarity[1] in answers, "binary"
    if row["dataset"] == "atoke":
        # Recast AToKe asks for a single entity, with aliases fixed by the pinned converter.
        return False, "entity_exact"
    if row["dataset"] == "minteval" and row["kind"].endswith(":counting"):
        if len(answers) == 1 and all(INTEGER.fullmatch(x) for x in (*answers, normalize(prediction))):
            return int(normalize(prediction)) == int(next(iter(answers))), "integer"
    return None, "bem"


class Equivalence:
    def __init__(self, device="cpu"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(JUDGE, revision=JUDGE_REV)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(JUDGE, revision=JUDGE_REV).to(device).eval()
        )
        self.device = device
        self.probabilities = {}

    def __call__(self, examples):
        missing = list(dict.fromkeys(x for x in examples if x not in self.probabilities))
        if missing:
            probabilities = self.predict(missing)
            self.probabilities.update(zip(missing, probabilities, strict=True))
        return [self.probabilities[x] for x in examples]

    def predict(self, examples):
        # Pinned model card: candidate is segment 0 and reference + question form segment 1.
        left = [f"[CLS] {p} [SEP]" for q, a, p in examples]
        right = [f"{a} [SEP] {q} [SEP]" for q, a, p in examples]
        features = self.tokenizer(left, right, add_special_tokens=False, padding=True, return_tensors="pt")
        if features["input_ids"].shape[1] > self.model.config.max_position_embeddings:
            raise ValueError("Equivalence input exceeds the judge window")
        with self.torch.inference_mode():
            prob = self.model(**features.to(self.device)).logits.softmax(-1)[:, 1]
        return prob.cpu().tolist()


def score_batch(batch, judge):
    results, requests = [], defaultdict(list)
    for i, row in enumerate(batch):
        correct, rule = deterministic(row)
        results.append(
            {
                "family": row["family"],
                "query": row["query"],
                "kind": row["kind"],
                "answer_correct": correct,
                "evidence_correct": None,
                "rule": rule,
                "answerable": not unanswerable(row),
                "explicit_abstention": abstains(row["prediction"]),
                "judge_input_hash": io.digest([row["question"], references(row), row["prediction"]])
                if rule == "bem"
                else None,
                "input_hash": io.digest([row["question"], row["gold"], row["prediction"]]),
            }
        )
        if correct is None:
            for ref in references(row):
                requests[row["question"], ref, row["prediction"]].append(i)
    probs = defaultdict(list)
    if requests:
        for k, p in zip(requests, judge(list(requests)), strict=True):
            for i in requests[k]:
                probs[i].append(p)
    for i, values in probs.items():
        results[i]["equivalence_probability"] = max(values)
        results[i]["answer_correct"] = max(values) > 0.5
    if any(type(r["answer_correct"]) is not bool for r in results):
        raise ValueError("A reference is missing")
    return results


def rescore(args, judge=None):
    dataset = args.dataset
    _, questions, source, _ = io.archive_cases(args.archive, dataset)
    folder = args.output / "p0" / dataset
    paths = {m: args.archive / dataset / m / "predictions.jsonl" for m in io.METHODS}
    with io.locked(folder):
        conf = io.manifest(
            folder,
            {
                **source,
                "judge": JUDGE,
                "judge_revision": JUDGE_REV,
                "judge_device": args.device,
                "archive_hashes": {m: io.file_hash(p) for m, p in paths.items()},
            },
        )
        for method in io.METHODS:
            rows = io.archived_rows(args.archive, dataset, method, questions)
            path = folder / (method + ".jsonl")
            saved = io.checkpoint(path, rows.keys())
            todo = [r for k, r in rows.items() if k not in saved]
            for start in range(0, len(todo), args.batch_size):
                batch = todo[start : start + args.batch_size]
                if judge is None and any(deterministic(r)[0] is None for r in batch):
                    judge = Equivalence(args.device)
                io.append(path, score_batch(batch, judge))
            if io.checkpoint(path, rows.keys()).keys() != rows.keys():
                raise ValueError("Incomplete rescoring")
        return conf

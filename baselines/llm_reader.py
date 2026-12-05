"""Prompted LLM notice reader: the model writes each notice's fields, the Temporal Resolver decides.

This is the extraction half of Graphiti/Zep-style memory: one generation per notice, with the
notices posted before it (ID, posting day, text) as context, so references such as "it now
takes effect 5 days later" or "replacing the change to Elm" can be resolved. Optional worked
examples come from the seen wording. Dates are written as ISO days, so a wrong day is a reading
error, not a format error. A notice whose output does not parse is dropped from the store.

  python -m baselines.llm_reader --data data/processed/timelinegen-stories-nl/test-unseen.jsonl \
      --output runs/nl/llm-0shot/test-unseen [--shots-from .../train-discourse.jsonl --shots 4]
"""
import argparse
from dataclasses import replace
from datetime import date, timedelta
import json
from pathlib import Path
import re

from baselines.selectors import resolve
from benchmarks.schema import read_episodes
from evaluation.fields import field_scores
from evaluation.runner import evaluate_methods

INSTRUCTIONS = """Read the last notice and write its fields as one JSON object:
{"subject": ..., "relation": ..., "value": ..., "effective": "YYYY-MM-DD", "last_day": "YYYY-MM-DD" or null,
 "shift": the shift it is limited to or null, "replaces": ID of the earlier notice it corrects or null}
Copy subject, relation and value exactly as written. Relative days ("tomorrow", "in 3 days", "last Friday")
count from the notice's posting day. If the notice only changes an earlier notice (for example moves its
start), give the full fields that result, including the earlier notice's subject, relation and value."""
KEYS = ("subject", "relation", "value", "effective", "last_day", "shift", "replaces")


def answer(record, earlier):
    """The expected JSON for a notice whose structured fields are known (worked examples)."""
    last = record.valid_until - timedelta(1) if record.valid_until else None
    return json.dumps({"subject": record.subject, "relation": record.relation, "value": record.value,
                       "effective": record.valid_from.isoformat(), "last_day": last and last.isoformat(),
                       "shift": record.condition, "replaces": record.supersedes if any(
                           o.memory_id == record.supersedes for o in earlier) else None})


def block(record, earlier):
    lines = ["Earlier notices:"] + ([f"[{o.memory_id}] posted {o.recorded_at}: {o.text}" for o in earlier]
                                    or ["(none)"])
    lines.append(f"Notice [{record.memory_id}] posted {record.recorded_at}: {record.text}")
    return "\n".join(lines)


def shots_from(path, k):
    """Up to `k` worked examples from one training episode: corrections and bounded notices first."""
    if k == 0:
        return ""
    episode = next(iter(read_episodes(path)))
    records = sorted(episode.records, key=lambda r: r.recorded_at)
    ranked = sorted(records, key=lambda r: (r.supersedes is None, r.valid_until is None, r.recorded_at))
    examples = []
    for r in ranked[:k]:
        earlier = [o for o in records if o.memory_id == r.supersedes]
        examples.append(f"{block(r, earlier)}\nJSON: {answer(r, earlier)}")
    return "Examples:\n\n" + "\n\n".join(examples) + "\n\nNow the task.\n"


def to_fields(text, earlier_ids):
    """Parsed output as record fields, or None if it is not a usable JSON object."""
    found = re.search(r"\{.*\}", text, re.S)
    try:
        out = json.loads(found[0]) if found else None
        start = date.fromisoformat(out["effective"])
        last = date.fromisoformat(out["last_day"]) if out.get("last_day") else None
    except (ValueError, TypeError, KeyError):
        return None
    if not all(isinstance(out.get(k), str) for k in ("subject", "relation", "value")):
        return None
    return {"subject": out["subject"], "relation": out["relation"], "value": out["value"], "valid_from": start,
            "valid_until": last + timedelta(1) if last else None, "condition": out.get("shift") or None,
            "supersedes": out.get("replaces") if out.get("replaces") in earlier_ids else None}


class LLMReader:
    def __init__(self, generate, examples=""):
        self.generate = generate  # prompt -> generated text
        self.examples = examples
        self.cache = {}
        self.log = []

    def read(self, record, visible):
        # Notices posted earlier are visible whenever this one is, so the context, and the
        # cached reading, do not depend on the query.
        earlier = [o for o in visible if o.recorded_at < record.recorded_at]
        key = (record.memory_id, record.text, tuple(o.memory_id for o in earlier))
        if key not in self.cache:
            prompt = f"{INSTRUCTIONS}\n\n{self.examples}{block(record, earlier)}\nJSON:"
            output = self.generate(prompt)
            self.cache[key] = to_fields(output, {o.memory_id for o in earlier})
            self.log.append({"memory_id": record.memory_id, "text": record.text, "output": output})
        return self.cache[key]

    def rebuild(self, records):
        visible = sorted(records, key=lambda r: (r.recorded_at, r.memory_id))
        return [replace(r, **f) for r in visible if (f := self.read(r, visible)) is not None]

    def select(self, records, query):
        return resolve(self.rebuild(records), query, corrections=True)


def hf_generate(model_id, revision=None, device=None, max_new_tokens=160):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16)
    model.to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval()

    def generate(prompt):
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        batch = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
        return tokenizer.decode(out[0, batch.input_ids.shape[1]:], skip_special_tokens=True)
    return generate


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="a TimelineGen-NL split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--revision")
    parser.add_argument("--device")
    parser.add_argument("--shots-from", type=Path, help="TimelineGen-NL training split for worked examples")
    parser.add_argument("--shots", type=int, default=0)
    args = parser.parse_args()
    episodes = list(read_episodes(args.data))
    if not episodes[0].source.endswith("-nl"):
        raise SystemExit("the LLM reader takes notice data (a -nl source)")
    if args.shots and not args.shots_from:
        raise SystemExit("--shots needs --shots-from")
    reader = LLMReader(hf_generate(args.model, args.revision, args.device),
                       shots_from(args.shots_from, args.shots) if args.shots else "")
    evaluate_methods(episodes, ["llm_reader"], {"llm_reader": reader}, args.output)
    scores = field_scores(episodes, lambda records, query: reader.rebuild(records))
    (args.output / "fields.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    with (args.output / "readings.jsonl").open("w", encoding="utf-8") as out:
        out.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in reader.log)
    print(json.dumps(scores))


if __name__ == "__main__":
    main()

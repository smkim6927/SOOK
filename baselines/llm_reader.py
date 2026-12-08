"""Prompted LLM notice reader: the model writes each notice's fields, the Temporal Resolver decides.

This is the extraction half of Graphiti/Zep-style memory: one generation per notice, with the
notices posted before it (ID, posting day, text) as context, so references such as "it now
takes effect 5 days later" or "replacing the change to Elm" can be resolved. A start given
relative to an event is stored as (event, offset) and dated when a note dating that event is
read, which may be posted later. Optional worked examples come from the seen wording. Dates are
ISO days, so a wrong day is a reading error, not a format error. A notice whose output does not
parse is dropped from the store.

  python -m baselines.llm_reader --data data/processed/timelinegen-stories-nl/test-unseen.jsonl \
      --output runs/nl/llm [--model Qwen/Qwen3-8B] [--shots-from .../train.jsonl --shots 4]
"""
import argparse
from dataclasses import replace
from datetime import date, timedelta
import json
from pathlib import Path
import re

from baselines.nl import blind
from baselines.selectors import resolve
from benchmarks.schema import EVENT, read_episodes
from evaluation.fields import field_scores
from evaluation.runner import evaluate_methods

INSTRUCTIONS = """Read the last notice and write its fields as one JSON object:
{"subject": ..., "relation": ..., "value": ..., "effective": "YYYY-MM-DD" or null, "last_day": "YYYY-MM-DD" or null,
 "shift": the shift it is limited to or null, "replaces": ID of the earlier notice it corrects or null,
 "status": "draft" if it is a draft or unsigned proposal else null,
 "anchor": the event its start is relative to or null, "offset_days": days after that event (-1 = the day before) or null}
Copy subject, relation and value exactly as written. Relative days ("tomorrow", "in 3 days", "last Friday")
count from the notice's posting day. If the notice only changes an earlier notice (for example moves its
start), give the full fields that result, including the earlier notice's subject, relation and value.
If the start is relative to an event, set effective to null and give anchor and offset_days. A note saying
when an event happened is {"subject": the event, "relation": "event", "value": "held", "effective": its day,
"last_day": its day}."""


def answer(record, earlier, events):
    """The expected JSON for a notice whose structured fields are known (worked examples)."""
    last = record.valid_until - timedelta(1) if record.valid_until else None
    anchored = record.anchor is not None
    return json.dumps({
        "subject": record.subject, "relation": record.relation, "value": record.value,
        "effective": None if anchored else record.valid_from.isoformat(), "last_day": last and last.isoformat(),
        "shift": record.condition,
        "replaces": record.supersedes if any(o.memory_id == record.supersedes for o in earlier) else None,
        "status": record.status, "anchor": record.anchor,
        "offset_days": (record.valid_from - events[record.anchor].valid_from).days if anchored else None})


def block(record, earlier):
    lines = ["Earlier notices:"] + ([f"[{o.memory_id}] posted {o.recorded_at}: {o.text}" for o in earlier]
                                    or ["(none)"])
    lines.append(f"Notice [{record.memory_id}] posted {record.recorded_at}: {record.text}")
    return "\n".join(lines)


KINDS = (("correction", lambda r: r.supersedes is not None), ("event-dated start", lambda r: r.anchor),
         ("draft", lambda r: r.status == "draft"), ("event note", lambda r: r.relation == EVENT),
         ("bounded", lambda r: r.valid_until is not None))


def shots_from(path, k):
    """Up to `k` worked examples from a training split, one per kind of notice in `KINDS` order."""
    examples, wanted = [], list(KINDS)[:k]
    for episode in read_episodes(path):
        events = {r.subject: r for r in episode.records if r.relation == EVENT}
        for name, test in list(wanted):
            record = next((r for r in episode.records if test(r)), None)
            if record is not None:
                earlier = [o for o in episode.records if o.memory_id == record.supersedes]
                examples.append(f"{block(record, earlier)}\nJSON: {answer(record, earlier, events)}")
                wanted.remove((name, test))
        if not wanted:
            break
    return "Examples:\n\n" + "\n\n".join(examples) + "\n\nNow the task.\n" if examples else ""


def to_fields(text, earlier_ids):
    """Parsed output as (record fields, event offset), or None if it is not a usable JSON object."""
    found = re.search(r"\{.*\}", text, re.S)
    try:
        out = json.loads(found[0]) if found else None
        start = date.fromisoformat(out["effective"]) if out.get("effective") else None
        last = date.fromisoformat(out["last_day"]) if out.get("last_day") else None
        offset = int(out["offset_days"]) if out.get("anchor") else None
    except (ValueError, TypeError, KeyError, AttributeError):
        return None
    if not all(isinstance(out.get(k), str) for k in ("subject", "relation", "value")):
        return None
    if start is None and offset is None:
        return None
    return ({"subject": out["subject"], "relation": out["relation"], "value": out["value"], "valid_from": start,
             "valid_until": last + timedelta(1) if last else None, "condition": out.get("shift") or None,
             "supersedes": out.get("replaces") if out.get("replaces") in earlier_ids else None,
             "status": "draft" if out.get("status") == "draft" else None,
             "anchor": out.get("anchor") or None}, offset)


class LLMReader:
    def __init__(self, generate, examples=""):
        self.generate = generate  # list of prompts -> list of generated texts
        self.examples = examples
        self.cache = {}
        self.log = []

    @staticmethod
    def earlier(record, visible):
        # Notices posted earlier are visible whenever this one is, so the context, and the
        # cached reading, do not depend on the query.
        return [o for o in visible if o.recorded_at < record.recorded_at]

    def key(self, record, visible):
        return record.memory_id, record.text, tuple(o.memory_id for o in self.earlier(record, visible))

    def prefetch(self, records):
        """Read every notice of `records` not read yet, in one batch."""
        visible = sorted(records, key=lambda r: (r.recorded_at, r.memory_id))
        todo = [r for r in visible if self.key(r, visible) not in self.cache]
        prompts = [f"{INSTRUCTIONS}\n\n{self.examples}{block(r, self.earlier(r, visible))}\nJSON:" for r in todo]
        for record, output in zip(todo, self.generate(prompts) if prompts else [], strict=True):
            ids = {o.memory_id for o in self.earlier(record, visible)}
            self.cache[self.key(record, visible)] = to_fields(output, ids)
            self.log.append({"memory_id": record.memory_id, "text": record.text, "output": output})

    def rebuild(self, records):
        self.prefetch(records)
        visible = sorted(records, key=lambda r: (r.recorded_at, r.memory_id))
        read = [(r, got) for r in visible if (got := self.cache[self.key(r, visible)]) is not None]
        events = {f["subject"]: f["valid_from"] for _, (f, _) in read if f["relation"] == EVENT and f["valid_from"]}
        out = []
        for r, (f, offset) in read:
            if f["anchor"] and f["valid_from"] is None and f["anchor"] in events:
                f = dict(f, valid_from=events[f["anchor"]] + timedelta(offset))
            out.append(replace(r, **f))
        return out

    def select(self, records, query):
        return resolve(self.rebuild(records), query, corrections=True)


def hf_generate(model_id, revision=None, device=None, batch_size=16, max_new_tokens=192):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16)
    model.to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval()

    def generate(prompts):
        outputs = []
        for start in range(0, len(prompts), batch_size):
            texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
                     for p in prompts[start:start + batch_size]]
            batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id)
            outputs += tokenizer.batch_decode(out[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
        return outputs
    generate.commit = getattr(model.config, "_commit_hash", None)
    return generate


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="TimelineGen-NL splits")
    parser.add_argument("--output", type=Path, required=True, help="one subfolder per split")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--revision")
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--shots-from", type=Path, help="TimelineGen-NL training split for worked examples")
    parser.add_argument("--shots", type=int, default=0)
    args = parser.parse_args()
    if args.shots and not args.shots_from:
        raise SystemExit("--shots needs --shots-from")
    todo = [p for p in args.data if not (args.output / p.stem / "metrics.json").exists()]
    if not todo:
        return
    generate = hf_generate(args.model, args.revision, args.device, args.batch_size)  # loaded once
    examples = shots_from(args.shots_from, args.shots) if args.shots else ""
    for path in todo:
        episodes = list(read_episodes(path))
        if not episodes[0].source.endswith("-nl"):
            raise SystemExit(f"{path}: the LLM reader takes notice data (a -nl source)")
        out = args.output / path.stem
        out.mkdir(parents=True, exist_ok=True)
        config = {"model": args.model, "revision": args.revision, "commit": generate.commit, "shots": args.shots,
                  "shots_from": str(args.shots_from) if args.shots else None, "data": str(path),
                  "batch_size": args.batch_size, "decoding": "greedy"}
        (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        reader = LLMReader(generate, examples)
        for episode in episodes:
            reader.prefetch([blind(r) for r in episode.records])
        evaluate_methods(episodes, ["llm_reader"], {"llm_reader": reader}, out)
        scores = field_scores(episodes, lambda records, query: reader.rebuild(records))
        (out / "fields.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
        with (out / "readings.jsonl").open("w", encoding="utf-8") as log:
            log.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in reader.log)
        print(path.stem, json.dumps(scores))


if __name__ == "__main__":
    main()

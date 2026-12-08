"""SOOK-JTD LLM runner: reply parsing, transcription schema, oracle anchor, and end-to-end scoring
with stand-in generators (no model)."""
import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.joint_dependency import logic
from benchmarks.joint_dependency.generator import generate_split, generate_sweep
from evaluation import jtd_llm

KIND_NAMES = {v: k for k, v in jtd_llm.KINDS.items()}


def transcribe(data):
    """A perfect transcription of a case input in the EXTRACT schema."""
    facts = {"requested_amount": data["facts"]["base"], **{k: v for k, v in data["facts"].items() if k != "base"}}
    clause = lambda c: c and ({"id": c["id"], "type": c["type"], "events": c["events"],  # noqa: E731
                               **{k: c[k] for k in ("op", "min") if k in c}} if c["type"] == "transitional"
                              else {"id": c["id"], "type": c["type"], "rule": c["rule"]})
    field = {v: k for k, v in jtd_llm.FIELDS.items()}
    return {"facts": facts,
            "events": [{"id": e["id"], "date": e["date"], "recorded": e["recorded"]} for e in data["events"]],
            "rules": [{"id": r["id"], "kind": KIND_NAMES[r["kind"]], "fact": r["fact"], "anchor": r["anchor"],
                       "lenity": r["lenity"],
                       "versions": [{"id": v["id"], "promulgated": v["promulgated"], "effective": v["effective_from"],
                                     "value": v["value"], "clause": clause(v["clause"])} for v in r["versions"]]}
                      for r in data["rules"]],
            "corrections": [{**c, "field": field[c["field"]]} for c in data["corrections"]],
            "question": {"cutoff": data["question"]["known_at"], **{k: data["question"][k]
                                                                    for k in ("rules", "decisions", "corrections")}}}


class Stand:
    """A stand-in generator answering from the case it finds in the prompt."""
    def __init__(self, cases, how):
        self.by_text, self.how, self.commit = {c["nl"]["en"]: c for c in cases}, how, "stand-in"

    def __call__(self, prompts, max_new_tokens, bar=None):
        out = []
        for p in prompts:
            case = next(c for text, c in self.by_text.items() if p.endswith(text) or text in p)
            out.append(self.how(case, p))
        return out


def perfect(case, prompt):
    if prompt.startswith((jtd_llm.EXTRACT["en"][:40], jtd_llm.EXTRACT_NEUTRAL["en"][:40])):
        return "```json\n" + json.dumps(transcribe(case["input"])) + "\n```"
    g = case["gold"]
    return "Reasoning... {\"draft\": 1}\n" + json.dumps({k: g[k] for k in ("anchors", "versions", "decisions", "propagation",
                                                                            "evidence")} | {"confidence": 0.9})


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = (list(generate_split("test_heldout", 12, seed=7)) + list(generate_sweep("order", 2, seed=7))
                     + list(logic.generate_sweep("op", 1, seed=7)))  # release v2: neutral text, clause operators

    def run_with(self, how, modes):
        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data", Path(tmp) / "run"
            data.mkdir()
            (data / "mix.jsonl").write_text("".join(json.dumps(c) + "\n" for c in self.cases), encoding="utf-8")
            args = jtd_llm.parse(["--data", str(data), "--splits", "mix", "--modes", *modes, "--output", str(out)])
            jtd_llm.run(args, Stand(self.cases, how))
            return {cond: json.loads((out / cond / "mix" / "metrics.json").read_text())
                    for m in modes for cond in jtd_llm.CONDITIONS[m]}

    def test_perfect_replies_score_perfectly(self):
        for cond, m in self.run_with(perfect, ["direct", "cot", "extract"]).items():
            self.assertEqual(m["joint"]["rate"], 1.0, cond)
            self.assertEqual(m["unparsed"] + m["schema_errors"] + m["execute_errors"], 0, cond)
            if cond.startswith("extract"):
                self.assertEqual(m["transcription"]["case_exact"]["rate"], 1.0)

    def test_garbage_and_broken_transcriptions_are_counted(self):
        def broken(case, prompt):
            if prompt.startswith((jtd_llm.EXTRACT["en"][:40], jtd_llm.EXTRACT_NEUTRAL["en"][:40])):
                obj = transcribe(case["input"])
                obj["rules"][0]["anchor"] = "E99"  # an event that does not exist
                return json.dumps(obj)
            return "I cannot tell."
        result = self.run_with(broken, ["direct", "extract"])
        self.assertEqual(result["direct"]["unparsed"], len(self.cases))
        self.assertEqual(result["direct"]["joint"]["rate"], 0.0)
        self.assertGreater(result["extract"]["execute_errors"], 0)
        self.assertLess(result["extract"]["transcription"]["rules.anchor"]["rate"], 1.0)
        # the oracle-anchor condition restores the anchor, so it recovers every case
        self.assertEqual(result["extract_oracle_anchor"]["joint"]["rate"], 1.0)

    def test_misread_anchor_date_changes_only_the_extracted_condition(self):
        def shifted(case, prompt):
            obj = transcribe(case["input"])
            anchor = obj["rules"][0]["anchor"]
            for e in obj["events"]:
                if e["id"] == anchor and e["date"]:
                    e["date"] = "1990-01-01"
            return json.dumps(obj)
        result = self.run_with(shifted, ["extract"])
        self.assertLess(result["extract"]["transcription"]["events.date"]["rate"], 1.0)
        self.assertEqual(result["extract_oracle_anchor"]["joint"]["rate"], 1.0)

    def test_clause_errors_are_classified_and_the_oracle_clause_restores_them(self):
        def misread(case, prompt):
            obj = transcribe(case["input"])
            for r in obj["rules"]:
                r["lenity"] = None                                   # every lenity clause left out
                for v in r["versions"]:
                    if v["clause"] and v["clause"].get("type") == "transitional":
                        v["clause"] = {**v["clause"], "events": v["clause"]["events"][:1]}  # an event dropped
                    elif v["clause"] is None:
                        v["clause"] = {"id": "X99", "type": "exemption", "rule": r["id"]}   # one made up
            return json.dumps(obj)
        result = self.run_with(misread, ["extract"])
        errors = result["extract"]["transcription_errors"]
        gold = [(r["lenity"], v["clause"]) for c in self.cases for r in c["input"]["rules"] for v in r["versions"]]
        lenity = sum(1 for c in self.cases for r in c["input"]["rules"] if r["lenity"])
        self.assertEqual(errors.get("rules.lenity", {}).get("missing", 0), lenity)
        self.assertEqual(errors["versions.clause"]["spurious"], sum(cl is None for _, cl in gold))
        self.assertTrue(any(k.startswith("wrong:") for k in errors["versions.clause"]))
        self.assertLess(result["extract"]["joint"]["rate"], 1.0)
        self.assertEqual(result["extract_oracle_clause"]["joint"]["rate"], 1.0)
        self.assertEqual(result["extract_oracle_clause"]["execute_errors"], 0)
        self.assertTrue(all(isinstance(n, int) for n in result["extract"]["execute_error_types"].values()))

    def test_schema_and_reply_parsing(self):
        self.assertEqual(jtd_llm.last_json('a {"x": 1} b {"y": {"z": 2}} c'), {"y": {"z": 2}})
        self.assertIsNone(jtd_llm.last_json("no json [1, 2]"))
        pred = jtd_llm.answer({"versions": ["R1.v1"], "decisions": {"D1": "grant"}, "confidence": 3, "evidence": "E1"})
        self.assertEqual((pred["versions"], pred["decisions"], pred["confidence"], pred["evidence"]), ({}, {}, None, []))
        obj = transcribe(self.cases[0]["input"])
        obj["events"][0]["recorded"] = "12 May 2021"
        with self.assertRaises(jtd_llm.SchemaError):
            jtd_llm.to_input(obj)
        del obj["question"]
        with self.assertRaises(jtd_llm.SchemaError):
            jtd_llm.to_input(obj)


if __name__ == "__main__":
    unittest.main()

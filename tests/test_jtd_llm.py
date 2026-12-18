"""SOOK-JTD LLM runner: reply parsing, transcription schema, oracle anchor, and end-to-end scoring
with stand-in generators (no model)."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.joint_dependency import logic
from benchmarks.joint_dependency.generator import generate_split, generate_sweep
from evaluation import jtd_errors, jtd_llm



def transcribe(data):
    """A perfect transcription of a case input in the EXTRACT schema."""
    return jtd_llm.schema_view(data)


def clause_pass(data):
    """A perfect reply to the staged clause prompt."""
    return {r["id"]: {"lenity": r["lenity"], "clauses": {v["id"]: v["clause"] for v in r["versions"]}}
            for r in transcribe(data)["rules"]}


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
    if prompt.startswith(jtd_llm.WORDS["en"]["clauses"][:40]):
        return json.dumps(clause_pass(case["input"]))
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
        # a reply cut inside its object: the nested complete object is not the answer
        self.assertIsNone(jtd_llm.last_json('{"versions": {"A": "v3"}, "decisions": {"D1": {"label": "app'))
        self.assertEqual(jtd_llm.last_json('note {A} then {"versions": {"A": "v3"}}'), {"versions": {"A": "v3"}})
        pred = jtd_llm.answer({"versions": ["R1.v1"], "decisions": {"D1": "grant"}, "confidence": 3, "evidence": "E1"})
        self.assertEqual((pred["versions"], pred["decisions"], pred["confidence"], pred["evidence"]), ({}, {}, None, []))
        obj = transcribe(self.cases[0]["input"])
        obj["events"][0]["recorded"] = "12 May 2021"
        with self.assertRaises(jtd_llm.SchemaError):
            jtd_llm.to_input(obj)
        del obj["question"]
        with self.assertRaises(jtd_llm.SchemaError):
            jtd_llm.to_input(obj)



def run_modes(cases, how, modes, folder, extra=()):
    """Metrics per condition of `modes` on `cases` written to `folder`/run (data in `folder`/data)."""
    data, out = Path(folder) / "data", Path(folder) / "run"
    data.mkdir(exist_ok=True)
    (data / "mix.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
    args = jtd_llm.parse(["--data", str(data), "--splits", "mix", "--modes", *modes, "--output", str(out), *extra])
    jtd_llm.run(args, Stand(cases, how))
    return {cond: json.loads((out / cond / "mix" / "metrics.json").read_text())
            for m in modes for cond in jtd_llm.CONDITIONS[m]}


class GuidedStagedRetryTests(unittest.TestCase):
    """Release v2 cases (neutral text) through the guided, staged and retry passes."""
    @classmethod
    def setUpClass(cls):
        cls.cases = list(logic.generate_split("test_ood_arity", 4, seed=7)) + list(logic.generate_sweep("op", 1, seed=7))

    def run_with(self, how, modes, extra=()):
        with tempfile.TemporaryDirectory() as tmp:
            return run_modes(self.cases, how, modes, tmp, extra)

    def test_perfect_replies_score_perfectly(self):
        for cond, m in self.run_with(perfect, ["guided", "staged"]).items():
            self.assertEqual(m["joint"]["rate"], 1.0, cond)
            self.assertEqual(m["unparsed"] + m["schema_errors"] + m["execute_errors"], 0, cond)
            if cond.endswith("_retry"):
                self.assertEqual(m["retry"], {"asked": 0, "executed": 0})

    def test_retry_asks_failed_transcriptions_once_with_the_error(self):
        broken = {c["case_id"] for c in self.cases[::2]}
        asked = []

        def how(case, prompt):
            if jtd_llm.WORDS["en"]["retry"].split("{previous}")[0].split("\n\n")[1] in prompt:
                asked.append(prompt)
                return json.dumps(transcribe(case["input"]))
            obj = transcribe(case["input"])
            if case["case_id"] in broken:
                obj["rules"][0]["anchor"] = "E99"
            return json.dumps(obj)
        result = self.run_with(how, ["guided"])
        self.assertEqual(result["guided"]["execute_errors"], len(broken))
        self.assertEqual(result["guided_retry"]["joint"]["rate"], 1.0)
        self.assertEqual(result["guided_retry"]["retry"], {"asked": len(broken), "executed": len(broken)})
        self.assertEqual(len(asked), len(broken))
        self.assertTrue(all('"E99"' in p and "cannot execute" in p for p in asked))
        self.assertTrue(all(p.startswith(jtd_llm.guided_prompt("en")) for p in asked))

    def test_staged_takes_the_clauses_from_the_clause_pass(self):
        prompts = []

        def how(case, prompt):
            prompts.append(prompt)
            if prompt.startswith(jtd_llm.WORDS["en"]["clauses"][:40]):
                return json.dumps(clause_pass(case["input"]))
            obj = transcribe(case["input"])
            for r in obj["rules"]:
                r["lenity"] = None
                for v in r["versions"]:
                    v["clause"] = None
            return json.dumps(obj)
        result = self.run_with(how, ["extract", "staged"])
        self.assertLess(result["extract"]["joint"]["rate"], 1.0)
        self.assertEqual(result["staged"]["joint"]["rate"], 1.0)
        clause_prompts = [p for p in prompts if p.startswith(jtd_llm.WORDS["en"]["clauses"][:40])]
        self.assertEqual(len(clause_prompts), len(self.cases))  # extract replies are cached, not asked again
        self.assertTrue(all("R1 (R1.v1" in p for p in clause_prompts))

    def test_original_prompts_and_cache_are_reused_read_only(self):
        config = {"prompts": jtd_llm._sha(json.dumps([jtd_llm.INSTRUCTIONS["en"], jtd_llm.INSTRUCTIONS_NEUTRAL["en"],
                                                      jtd_llm.COT["en"], jtd_llm.EXTRACT["en"],
                                                      jtd_llm.EXTRACT_NEUTRAL["en"], jtd_llm.TOKENS]))}
        self.assertEqual(config["prompts"], "e29bee332c38")  # changing it invalidates every archived reply cache
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            run_modes(self.cases, perfect, ["extract"], first)
            store = Path(first) / "run" / "extract" / "mix" / "replies.jsonl"
            before = store.read_bytes()

            def no_extract(case, prompt):
                self.assertFalse(prompt.startswith(jtd_llm.EXTRACT_NEUTRAL["en"]) and "Your previous answer" not in prompt
                                 and not prompt.startswith(jtd_llm.guided_prompt("en")))
                return perfect(case, prompt)
            result = run_modes(self.cases, no_extract, ["extract", "staged"], second,
                               ["--reuse", str(Path(first) / "run")])
            self.assertEqual(store.read_bytes(), before)
            copied = Path(second) / "run" / "extract" / "mix" / "replies.jsonl"
            self.assertEqual(len(copied.read_text().splitlines()), len(self.cases))
            self.assertEqual(result["staged"]["joint"]["rate"], 1.0)

    def test_guided_and_clause_prompts_need_the_neutral_phrasebook(self):
        v1 = next(iter(generate_split("test_heldout", 1, seed=7)))
        with self.assertRaises(ValueError):
            jtd_llm.prompt(v1, "guided", "en")
        self.assertIn(jtd_llm.render(jtd_llm.EXAMPLE, "en", "neutral"), jtd_llm.guided_prompt("en"))

    def test_merge_keeps_the_first_pass_where_the_clause_pass_is_silent(self):
        first = transcribe(self.cases[-1]["input"])
        rid = first["rules"][0]["id"]
        vid = first["rules"][0]["versions"][0]["id"]
        merged = jtd_llm.merge(first, {rid: {"clauses": {vid: {"id": "X9", "type": "exemption", "rule": rid}}}})
        self.assertEqual(merged["rules"][0]["versions"][0]["clause"]["id"], "X9")
        self.assertEqual(merged["rules"][0]["lenity"], first["rules"][0]["lenity"])
        self.assertEqual(jtd_llm.merge(first, None), first)
        self.assertEqual(jtd_llm.merge(first, {rid: "garbage"}), first)


class ErrorReportTests(unittest.TestCase):
    def test_report_lists_clause_errors_with_gold_and_transcribed(self):
        cases = list(logic.generate_sweep("op", 1, seed=7))

        def misread(case, prompt):
            obj = transcribe(case["input"])
            for r in obj["rules"]:
                for v in r["versions"]:
                    if v["clause"] and v["clause"].get("op") == "at_least":
                        v["clause"] = {k: x for k, x in v["clause"].items() if k != "min"} | {"op": "all"}
            return json.dumps(obj)
        with tempfile.TemporaryDirectory() as tmp:
            run_modes(cases, misread, ["extract"], tmp)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                jtd_errors.main([str(Path(tmp) / "run"), "--data", str(Path(tmp) / "data"), "--conditions", "extract"])
        text = out.getvalue()
        self.assertIn("| clause | transitional/at_least |", text)
        self.assertIn("wrong:min,op", text)
        self.assertIn('"op": "at_least"', text)


if __name__ == "__main__":
    unittest.main()

"""Scope, then answer (docs/44): the rewrite as known keeps the gold answer; scope parsing and scores."""
import json
from pathlib import Path
import unittest

from benchmarks.joint_dependency import factorial as F
from benchmarks.joint_dependency.resolver import outputs, resolve
from sook.lm import view as V


class ViewTests(unittest.TestCase):
    def cases(self):
        return [c for i in range(10) for c in F.family("dev", i)]

    def test_rewrite_keeps_gold(self):
        n = 0
        for c in self.cases():
            d = c["input"]
            if V.cutoff(d) is None:
                self.assertEqual(V.late_records(d), [])
                continue
            n += 1
            view = V.as_known(d, V.late_records(d))
            self.assertIsNone(V.cutoff(view))
            self.assertEqual(outputs(resolve(view, None)), outputs(resolve(d, V.cutoff(d))))
            self.assertIsNotNone(V.view_prompt(d, V.late_records(d)))
            kept = V.as_known(d, V.late_records(d), keep_cutoff=True)  # the cutoff then excludes nothing more
            self.assertEqual(V.cutoff(kept), V.cutoff(d))
            self.assertEqual(outputs(resolve(kept, V.cutoff(d))), outputs(resolve(d, V.cutoff(d))))
            self.assertIn(V.cutoff(d), V.view_prompt(d, V.late_records(d), keep_cutoff=True))
        self.assertGreater(n, 10)

    def test_leak_cells_meet(self):
        """After the gold rewrite, C11 and C10 of a family whose correction is logged after the cutoff are the
        same case: the leaked correction is gone."""
        for c11 in [c for c in self.cases() if c["variant"] == "C11" and c["factors"]["factorial"]["after_cutoff"]]:
            c10 = next(c for c in self.cases() if c["family_id"] == c11["family_id"] and c["variant"] == "C10")
            for keep in (False, True):
                a, b = (V.view_prompt(x["input"], V.late_records(x["input"]), keep_cutoff=keep) for x in (c11, c10))
                self.assertEqual(a, b)

    def test_scope_io(self):
        d = next(c["input"] for c in self.cases() if V.cutoff(c["input"]) is not None)
        target = V.scope_target(d)
        self.assertEqual(V.parse_scope("thinking... " + target), V.late_records(d))
        self.assertIsNone(V.parse_scope("no json"))
        self.assertIn("8. Scope", V.scope_prompt(d))
        s = V.scope_score([(["E1", "C1"], ["E1", "C1"]), (["E1"], ["E1", "C1"]), (None, ["C1"])])
        self.assertAlmostEqual(s["exact"], 1 / 3)
        self.assertAlmostEqual(s["precision"], 1.0)
        self.assertAlmostEqual(s["recall"], 3 / 5)
        self.assertAlmostEqual(s["unparsed"], 1 / 3)

    @unittest.skipUnless(Path("data/processed/jtd-factorial/test.jsonl").exists(), "built data")
    def test_built_splits(self):
        n = 0
        for path in sorted(Path("data/processed").glob("jtd-*/test*.jsonl")):
            for line in path.open(encoding="utf-8"):
                d = json.loads(line)["input"]
                if V.cutoff(d) is not None:
                    n += 1
                    self.assertEqual(outputs(resolve(V.as_known(d, V.late_records(d)), None)), outputs(resolve(d, V.cutoff(d))))
        self.assertGreater(n, 1000)

    def test_scope_cells_script(self):
        """scripts/scope_cells.py reads only replies cached under the run's tag and counts over- and under-cuts."""
        import hashlib
        import importlib.util
        import tempfile
        spec = importlib.util.spec_from_file_location("scope_cells", "scripts/scope_cells.py")
        S = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(S)
        inputs = {i: d for i, d in V.load_inputs("f-test").items() if V.late_records(d)}
        ids = sorted(inputs)[:6]
        tag = "t"
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "f-test").mkdir()
            rows = []
            for n, i in enumerate(ids):
                gold = V.late_records(inputs[i])
                late = gold if n < 4 else (gold + ["X9"] if n == 4 else gold[1:])  # 4 exact, 1 over, 1 under
                key = hashlib.sha256((tag + V.scope_prompt(inputs[i])).encode()).hexdigest()[:16]
                rows.append({"id": i, "key": key, "reply": json.dumps({"late": late})})
            rows.append({"id": ids[0], "key": "other-tag", "reply": "{}"})  # another run's cache line is ignored
            (Path(tmp) / "f-test" / "scopes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            pairs = S.scopes(Path(tmp) / "f-test", {i: inputs[i] for i in ids}, tag)
        self.assertEqual(len(pairs), 6)
        self.assertAlmostEqual(V.scope_score(list(pairs.values()))["exact"], 4 / 6)
        self.assertEqual(S.cut_errors(list(pairs.values())), {"cases": 6, "over": 1 / 6, "under": 1 / 6})
        meta = S.factorial_meta("f-test")
        self.assertEqual(sum(len(v) for v in S.cells(pairs, meta).values()), 6)
        self.assertTrue(all(k[0] in ("C10", "C11") for k in S.cells(pairs, meta)))

    def test_scope_rows_keep_pair_order(self):
        """view-cut-bal: two scope-only units per v2 training world with a cutoff, the pair units in their order."""
        from collections import Counter
        from random import Random
        from sook.lm import train as T
        inputs = V.load_inputs("train")
        units = [("pair", i) for i in range(300)]
        out = T.with_scope_rows(units, inputs, "v2", 2, Random(0))
        self.assertEqual([u for u in out if u[0] == "pair"], units)
        extra = Counter(i for k, i in out if k == "scope")
        want = {i for i, d in inputs.items() if i.startswith("v2:") and V.cutoff(d) is not None}
        self.assertEqual(set(extra), want)
        self.assertEqual(set(extra.values()), {2})
        self.assertEqual(len(out), 300 + 2 * len(want))
        self.assertIn("scope", {k for k, _ in out[:50]})  # spread through the run, not appended
        self.assertEqual(T.CONDITIONS["view-cut-bal"]["stream"], "view-cut")
        # the compute control has as many units as view-cut-bal: 1,600 pairs + two passes over the v2 cutoff worlds
        self.assertEqual(T.CONDITIONS["cad++"]["max_pairs"], 1600 + 2 * len(want))


class PromptBaselineTests(unittest.TestCase):
    """sook.lm.evaluate modes recall (Asai-style) and view-list(-oracle): which prompts reach the model."""

    def run_mode(self, mode):
        import tempfile
        from sook.lm import evaluate as E
        seen = []

        def generate(prompts, max_new_tokens, bar=None):
            seen.extend((p, max_new_tokens) for p in prompts)
            return ['{"late": ["E1"]}' if "8. Scope" in p else "{}" for p in prompts]
        with tempfile.TemporaryDirectory() as tmp:
            args = E.parse(["--mode", mode, "--splits", "f-test", "--limit", "3", "--output", tmp, "--model", "fake"])
            E.run(args, generate=generate)
            summary = json.loads((Path(tmp) / "summary.json").read_text())
        return seen, summary

    def test_recall(self):
        from sook.lm import evaluate as E
        seen, summary = self.run_mode("recall")
        self.assertTrue(seen and all(p.endswith(E.RECALL) and n == 512 + E.RECALL_TOKENS for p, n in seen))
        self.assertEqual(summary["max_new_tokens"], 512 + E.RECALL_TOKENS)

    def test_list_modes_keep_the_case(self):
        from sook.lm import evaluate as E
        inputs = V.load_inputs("f-test")
        for mode in ("view-list-oracle", "view-list"):
            seen, summary = self.run_mode(mode)
            answers = [p for p, _ in seen if "8. Scope" not in p]
            noted = [p for p in answers if "after the query's cutoff (do not use them)" in p]
            self.assertTrue(noted)
            for p in noted:  # the original prompt, unchanged, with the list under it
                original = p.split("\n\nRecords logged or issued after")[0]
                self.assertTrue(any(V.cutoff(d) is not None and original.endswith(V.render(d, "en", "neutral"))
                                    for d in inputs.values()))
            if mode == "view-list":  # the model's list (E1), not the true one
                self.assertTrue(all(p.endswith(E.list_note(["E1"])) for p in noted))
                self.assertTrue(any("8. Scope" in p for p, _ in seen))
            else:
                self.assertFalse(any("8. Scope" in p for p, _ in seen))
                self.assertEqual(summary["splits"]["f-test"]["scope"]["exact"], 1.0)


class CritiqueTests(unittest.TestCase):
    """sook.lm.critique (TCFT-style baseline): the leaked outputs, the candidate and the exact critique."""

    def test_leaked_outputs_and_targets(self):
        from sook.lm import critique as K
        from sook.lm import train as T
        from sook.lm.data import example
        some = after = 0
        for i in range(10):
            fam = {c["variant"]: c for c in F.family("dev", i)}
            for variant, c in fam.items():
                d, over = c["input"], K.leaked(c["input"])
                if V.cutoff(d) is None:
                    self.assertEqual(over, {})
                    continue
                known = outputs(resolve(d, V.cutoff(d)))
                self.assertTrue(all(known[f] != v for f, v in over.items()))
                self.assertEqual({**known, **over}, outputs(resolve(d, None)))
                ex = example(c, "f")
                cand = T.response(ex, "answer", over)
                self.assertEqual(cand != T.response(ex, "answer"), bool(over))
                prompt = K.critique_prompt(d, cand)
                self.assertTrue(prompt.endswith("## Candidate answer\n" + cand) and "8. Critique" in prompt)
                target = json.loads(K.critique_target(over))
                self.assertEqual(target, {"violations": list(over), "verdict": "inadmissible" if over else "admissible"})
                some += bool(over)
                # the leak the 2x2 measures: on C11 with the correction logged after the cutoff, using it changes outputs
                if variant == "C11" and c["factors"]["factorial"]["after_cutoff"]:
                    after += 1
                    self.assertTrue(over)
        self.assertGreater(some, 5)
        self.assertGreater(after, 0)
        self.assertEqual(T.CONDITIONS["tcft"]["stream"], "cad+")


if __name__ == "__main__":
    unittest.main()

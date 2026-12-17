"""SOOK-Real in the lm format: rendering, scope, the 2x2 rows, and the prompt-only evaluation modes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from sook.lm import evaluate as E
from sook.lm import real as R
from sook.lm import train as T
from sook.lm import view as V

REAL = Path("data/processed/real")


def statute(variant, cutoff, late, gold, leak=None, after=False):
    recs = [{"id": "v1", "version_id": "a@1", "promulgated": "2011-07-25", "effective": "2011-10-26", "text": "old"}]
    if late:
        recs.append({"id": "v2", "version_id": "a@2", "promulgated": "2016-01-28", "effective": "2016-04-29", "text": "new"})
    c = {"case_id": f"s-1-{variant}", "family_id": "s-1", "variant": variant, "article": "법 제1조", "target": "2021-01-14",
         "cutoff": cutoff, "after_cutoff": after, "records": recs, "late_records": [], "gold": gold, "leak_answer": leak,
         "shown_text_differs": True}
    c["text"] = R.text(c)
    return c


def family():
    return [statute("C00", None, False, "v1"), statute("C01", None, True, "v2"),
            statute("C10", "2013-10-26", False, "v1"), statute("C11", "2013-10-26", True, "v1", "v2", True)]


class RealFormatTests(unittest.TestCase):
    def test_scope_and_view_of_the_leak_cell(self):
        c00, c01, c10, c11 = family()
        self.assertEqual(V.late_records(c11), ["v2"])
        self.assertEqual(V.late_records(c01), [])  # no cutoff, nothing is late
        self.assertEqual(json.loads(V.scope_target(c11)), {"late": ["v2"]})
        # the rewrite of C11 with the right list is the C10 prompt (cutoff kept) or the C00 prompt (cutoff dropped)
        self.assertEqual(V.view_prompt(c11, ["v2"], keep_cutoff=True), R.instruction(c10) + "\n\n" + c10["text"])
        self.assertEqual(V.view_prompt(c11, ["v2"]), R.instruction(c00) + "\n\n" + c00["text"])
        self.assertIsNone(V.view_prompt(c11, ["v1", "v2"]))
        self.assertEqual(V.leak_values(c11), {"A": "v2"})
        self.assertEqual(V.leak_values(c10), {})

    def test_examples_pairs_and_rows(self):
        cases = family()
        ex = [R.example(c, "rs") for c in cases]
        pairs = R.pairs_of(cases, "rs")
        self.assertEqual([p["change"] for p in pairs], [["A"], [], [], ["A"]])
        self.assertEqual(ex[3]["negatives"][0]["outputs"], {"A": "v2"})
        leaked = {e["id"]: {"A": "v2" if e["variant"] in ("C01", "C11") else "v1"} for e in ex}  # ignores the cutoff
        row = R.fam_rows(ex, leaked)[0]
        self.assertEqual([row[c] for c in R.CELLS], [True, True, True, False])
        self.assertEqual(row["leaked"], (1, 1))
        self.assertTrue(row["after"])
        res = E.score_split(ex, pairs, {i: {"versions": v, "decisions": {}} for i, v in leaked.items()})
        self.assertEqual(res["joint"], 0.75)

    @unittest.skipUnless((REAL / "statute" / "test.jsonl").exists(), "SOOK-Real is not built here")
    def test_text_is_rendered_as_the_builders_render_it(self):
        for split in ("rs-test", "ra-test"):
            for c in R.load_inputs(split, REAL).values():
                self.assertEqual(R.text(c), c["text"])
                if c["variant"] == "C11":
                    self.assertEqual(R.late_records(c), c["late_records"] if c["after_cutoff"] else [])


class TempoRewardTests(unittest.TestCase):
    def test_gate(self):
        leak = {"A": "v2"}
        texts = ['{"versions": {"A": "v1"}, "decisions": {}}', '{"versions": {"A": "v2"}, "decisions": {}}', "no json"]
        counts = [T.leak_count(t, leak) for t in texts]
        self.assertEqual(counts, [0, 1, None])
        out = T.tempo_rewards(counts, [2.0, 0.0, -1.0])
        self.assertEqual(out[0], 1.0)
        self.assertAlmostEqual(out[1], 0.6065, places=3)
        self.assertEqual(out[2], 0.0)
        self.assertEqual(T.tempo_rewards([0, 0, None], [2.0, 0.0, -1.0]), [2.0, 0.0, -1.0])  # performance mode
        self.assertEqual(T.CONDITIONS["grpo-tempo"]["stream"], "grpo")


class PromptModeTests(unittest.TestCase):
    """A scripted model that ignores the cutoff unless the prompt removes the late record or tells it off."""

    def run_mode(self, mode, given=None):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cases = family()
            scope_file = None
            if given is not None:
                scope_file = tmp / "given.jsonl"
                scope_file.write_text("".join(json.dumps({"id": f"rs:{c['case_id']}", "late": given}) + "\n" for c in cases[2:]))
            (tmp / "real" / "statute").mkdir(parents=True)
            (tmp / "real" / "statute" / "test.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
            data = tmp / "lm"
            data.mkdir()
            R.write(data, "rs-test", [R.example(c, "rs") for c in cases], R.pairs_of(cases, "rs"), {"files": {}, "counts": {}})
            calls = []

            def generate(prompts, max_new_tokens, bar=None):
                out = []
                for p in prompts:
                    calls.append(p)
                    if p.startswith("Rewrite the case file"):
                        body = p.split("\n\n", 1)[1]
                        out.append("\n".join(x for x in body.split("\n") if not x.startswith("v2:")))
                    elif p.startswith("Audit"):
                        out.append('{"late": ["v2"]}')
                    elif p.startswith(R.HEAD["statute"] + "\nScope: do not answer yet, and do not name the record"):
                        out.append('Limit: {"until": "2013. 10. 26.", "by": "promulgated", "through": true}')
                    elif p.startswith(R.HEAD["statute"] + "\nScope"):
                        out.append('{"late": ["v2"]}' if "까지 공포된" in p else '{"late": []}')
                    else:
                        pick = "v2" if "\nv2:" in p and "Answer again" not in p else "v1"
                        out.append(f'Evidence: {pick}\n{{"versions": {{"A": "{pick}"}}, "decisions": {{}}}}')
                return out

            args = SimpleNamespace(output=tmp / "out", mode=mode, adapter=None, tau=[0.5], tag="t", model="m", revision=None,
                                   backend="auto", max_model_len=8192, api_extra=None, splits=["rs-test"], data=data,
                                   limit=None, max_new_tokens=64, v2=tmp, factorial=tmp, real=tmp / "real",
                                   keep_cutoff=True, scope_file=scope_file)
            E.run(args, generate)
            return json.loads((tmp / "out" / "rs-test" / "metrics.json").read_text()), calls

    def test_answer_leaks_and_the_two_step_modes_do_not(self):
        m, _ = self.run_mode("answer")
        self.assertEqual(m["factorial"]["leak_effect"]["rate"], 1.0)
        for mode in ("s2a", "audit", "view"):
            m, calls = self.run_mode(mode)
            self.assertEqual(m["joint"], 1.0, mode)
            self.assertEqual(m["factorial"]["leak_effect"]["rate"], 0.0, mode)
        m, calls = self.run_mode("audit")
        self.assertEqual(m["audit"]["flagged"], 0.5)  # C11 of the two cutoff cases
        self.assertEqual(m["audit"]["calls_per_case"], 1.75)  # 4 answers + 2 audits (C10, C11) + 1 regeneration
        m, calls = self.run_mode("s2a")
        self.assertEqual(m["s2a"], {"cases": 2, "fallback": 0.0, "late_kept": 0.0, "lost": 0.0})
        m, calls = self.run_mode("cutoff-meta")
        self.assertTrue(all("knowledge of this file ends" in p for p in calls))

    def test_scope_as_a_rule_and_from_a_file(self):
        m, calls = self.run_mode("view-rule")  # the limit is read from the reply, the list is the program's
        self.assertEqual((m["joint"], m["factorial"]["leak_effect"]["rate"]), (1.0, 0.0))
        self.assertEqual((m["scope"]["exact"], m["scope"]["rule_exact"], m["scope"]["rule_cases"]), (1.0, 1.0, 2))
        self.assertTrue(any('"until" is the limit date' in p for p in calls))
        m, _ = self.run_mode("view-file", given=["v2"])
        self.assertEqual((m["joint"], m["factorial"]["leak_effect"]["rate"]), (1.0, 0.0))
        m, _ = self.run_mode("view-file", given=[])  # a module that excludes nothing leaves the leak in place
        self.assertEqual(m["factorial"]["leak_effect"]["rate"], 1.0)


class RuleScopeTests(unittest.TestCase):
    def test_rule_of_each_kind(self):
        _, _, c10, c11 = family()
        rule = {"until": "2013-10-26", "by": "promulgated", "through": True}
        self.assertEqual(R.scope_rule(c11), rule)
        self.assertEqual(json.loads(V.scope_target(c11, "rule")), rule)
        self.assertEqual(V.scope_target(c11, "rule"), V.scope_target(c10, "rule"))  # the limit does not depend on the records
        self.assertEqual(V.read_scope(json.dumps(rule), c11, "rule")[0], ["v2"])
        # the other date of the same records, the day itself, and a year alone
        self.assertEqual(V.read_scope('{"until": "2016-01-28", "by": "promulgated", "through": false}', c11, "rule")[0], ["v2"])
        self.assertEqual(V.read_scope('{"until": "2016-01-28", "by": "promulgated", "through": true}', c11, "rule")[0], [])
        self.assertEqual(V.read_scope('{"until": "2016-02-01", "by": "effective", "through": true}', c11, "rule")[0], ["v2"])
        self.assertEqual(V.read_scope('{"until": "2016", "by": "effective", "through": true}', c11, "rule")[0], [])
        self.assertEqual(V.read_scope('{"until": null}', c11, "rule")[0], [])
        for bad in ('{"late": ["v2"]}', '{"until": "soon", "by": "promulgated", "through": true}',
                    '{"until": "2016-01-28", "by": "start", "through": true}', '{"until": "2016-01-28", "by": "promulgated"}'):
            self.assertIsNone(V.read_scope(bad, c11, "rule")[0], bad)

    def test_a_kind_without_a_stated_date_keeps_the_list(self):
        c = dict(family()[3], task="facts", late_records=["v2"])
        self.assertIsNone(R.scope_rule(c))
        self.assertEqual(json.loads(V.scope_target(c, "rule")), {"late": ["v2"]})
        self.assertEqual(V.read_scope('{"late": ["v2"]}', c, "rule"), (["v2"], None))

    def test_role_names_the_date_of_the_limit(self):
        base = dict(family()[3], task="role", cutoff="2016-02-01")
        pro, eff = dict(base, basis="promulgated"), dict(base, basis="effective")
        self.assertEqual((R.late_records(pro), R.late_records(eff)), ([], ["v2"]))
        self.assertIn("2016-02-01까지 공포된 기록만", R.text(pro))
        self.assertIn("2016-02-01까지 시행된 기록만", R.text(eff))
        self.assertEqual(R.scope_rule(eff), {"until": "2016-02-01", "by": "effective", "through": True})
        self.assertEqual(R.rule_late(eff, R.read_rule(R.scope_rule(eff), eff)), ["v2"])

    def test_the_rule_gives_the_gold_list_on_every_built_case(self):
        n = 0
        for folder in R.KINDS.values():
            for path in sorted((REAL / folder).glob("*.jsonl")) if (REAL / folder).exists() else []:
                for c in R.read(path):
                    rule = R.scope_rule(c) if R.is_real(c) else None
                    if rule is None:
                        continue
                    n += 1
                    self.assertEqual(sorted(R.rule_late(c, R.read_rule(rule, c))), sorted(R.late_records(c)), c["case_id"])
        if not n:
            self.skipTest("no SOOK-Real files here")

    def test_training_rows_of_the_rule_condition(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        cases = family()
        ex = {f"rs:{c['case_id']}": R.example(c, "rs") for c in cases}
        inputs = {f"rs:{c['case_id']}": c for c in cases}
        seen = []

        def logps(model, enc, rows, device, **_):
            seen.append(rows)
            return None, torch.zeros(len(rows), 2, 5, requires_grad=True), SimpleNamespace(labels=torch.zeros(len(rows), 2, dtype=torch.long), keep=2), None

        real_logps, T.logps = T.logps, logps
        try:
            c11 = f"rs:{cases[3]['case_id']}"
            for cond in ("view-rule", "view-cut-bal"):
                cfg, log = T.CONDITIONS[cond], {"scope": [], "nll": []}
                T.step_loss(("scope", c11), cfg, None, None, None, None, ex, [], {}, None, "cpu", log, inputs=inputs)
                pair = {"a": f"rs:{cases[2]['case_id']}", "b": c11}
                T.step_loss(("pair", 0), cfg, None, None, None, None, ex, [pair], {}, None, "cpu", log, inputs=inputs)
        finally:
            T.logps = real_logps
        rule, listed = seen[0][0], seen[3][0]  # per condition: the scope row, then the two worlds of the pair
        self.assertEqual(json.loads(rule[1]), {"until": "2013-10-26", "by": "promulgated", "through": True})
        self.assertIn('"until" is the limit date', rule[0])
        self.assertEqual(json.loads(listed[1]), {"late": ["v2"]})
        # a pair: per world with a cutoff the answer on the rewritten case and the scope row; the answer rows are the same
        self.assertEqual([r[0][1] for r in seen[1:3]], [r[0][1] for r in seen[4:6]])
        self.assertEqual(seen[2][1], rule)
        self.assertEqual(seen[2][0][0], V.view_prompt(cases[3], ["v2"], keep_cutoff=True))

    def test_condition(self):
        a, b = T.CONDITIONS["view-rule"], T.CONDITIONS["view-cut-bal"]
        self.assertEqual({k: v for k, v in a.items() if k not in ("scope", "infer")}, {k: v for k, v in b.items() if k != "infer"})
        self.assertEqual(R.parse_variant("v3-with-rr-f200"), (R.V3 + ("rr",), R.V3 + ("rr", "rk"), 200))


if __name__ == "__main__":
    unittest.main()

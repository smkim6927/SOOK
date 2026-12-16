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

    def run_mode(self, mode):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cases = family()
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
                    elif p.startswith(R.HEAD["statute"] + "\nScope"):
                        out.append('{"late": ["v2"]}' if "까지 공포된" in p else '{"late": []}')
                    else:
                        pick = "v2" if "\nv2:" in p and "Answer again" not in p else "v1"
                        out.append(f'Evidence: {pick}\n{{"versions": {{"A": "{pick}"}}, "decisions": {{}}}}')
                return out

            args = SimpleNamespace(output=tmp / "out", mode=mode, adapter=None, tau=[0.5], tag="t", model="m", revision=None,
                                   backend="auto", max_model_len=8192, api_extra=None, splits=["rs-test"], data=data,
                                   limit=None, max_new_tokens=64, v2=tmp, factorial=tmp, real=tmp / "real",
                                   keep_cutoff=True)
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


if __name__ == "__main__":
    unittest.main()

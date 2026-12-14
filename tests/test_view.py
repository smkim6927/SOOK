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


if __name__ == "__main__":
    unittest.main()

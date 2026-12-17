"""SOOK-Real multi: four questions over one file's records, and the training-variant names."""
import importlib.util
import json
from pathlib import Path
from random import Random
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_real_multi", ROOT / "scripts" / "build_real_multi.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
R = M.R

RECORDS = [{"id": "F1", "start": "1985", "label": "1985", "text": "Port"}, {"id": "F2", "start": "1989", "label": "1989", "text": "Pahang"},
           {"id": "F3", "start": "1996", "label": "May 1996", "text": "Stock Exchange"}, {"id": "F4", "start": "1999", "label": "1999", "text": "Navy"}]


def source(after):
    """The four tenure cases of one family: after = the cutoff excludes F3 and F4; else only F4 is toggled."""
    cutoff, toggled = ("1990", ["F3", "F4"]) if after else ("1999", ["F4"])
    kept = [r for r in RECORDS if r["id"] not in toggled]
    cells = {}
    for cell in R.CELLS:
        full, anchored = cell[2] == "1", cell[1] == "1"
        gold = "F4" if full and not (anchored and after) else kept[-1]["id"]
        cells[cell] = {"family_id": "f1", "variant": cell, "task": "tenure", "subject": "Ada Example", "relation": "member of sports team",
                       "target": "2000", "cutoff": cutoff if anchored else None, "after_cutoff": after,
                       "records": RECORDS if full else kept, "gold": gold, "meta": {"relation": "P54"}}
    return cells


class MultiTests(unittest.TestCase):
    def test_rule(self):
        a = M.answers(RECORDS, None, "2000", "1987", "tenure")
        self.assertEqual(a, {"A": "F4", "B": "F1", "C": "4", "D": "F3"})
        self.assertEqual(M.answers(RECORDS, "1990", "2000", "1987", "tenure"), {"A": "F2", "B": "F1", "C": "2", "D": "F1"})
        self.assertEqual(M.answers(RECORDS[:1], None, "2000", "1987", "tenure")["D"], "none")
        law = [{"id": "v1", "promulgated": "2011-07-25", "effective": "2011-10-26"}, {"id": "v2", "promulgated": "2016-01-28", "effective": "2016-04-29"}]
        self.assertEqual(M.answers(law, "2016-03-01", "2021-01-14", "2012-01-01", "statute"), {"A": "v2", "B": "v1", "C": "2", "D": "v1"})
        self.assertEqual(M.answers(law, "2013-10-26", "2021-01-14", "2012-01-01", "statute"), {"A": "v1", "B": "v1", "C": "1", "D": "none"})

    def test_family_revises_three_outputs_and_keeps_one(self):
        for after in (True, False):
            fam = M.family(source(after), "multi_tenure", "m1", Random(3))
            c00, c01, c10, c11 = fam
            self.assertEqual({c["gold"]["B"] for c in fam}, {c00["gold"]["B"]})
            self.assertTrue(all(c01["gold"][f] != c00["gold"][f] for f in "ACD"))
            self.assertEqual(c11["gold"], c10["gold"] if after else c01["gold"])
            self.assertEqual(c11["late_records"], ["F3", "F4"] if after else [])
            self.assertEqual(c11["leak_answer"], {"A": "F4", "C": "4", "D": "F3"} if after else None)
            self.assertLess(c11["then"], "1996" if after else "1999")
            self.assertIn("Questions:\nA. Which record applies in 2000?\nB. Which record applied in ", c11["text"])
            self.assertEqual(R.text(c11), c11["text"])
            ex = [R.example(c, "mt") for c in fam]
            self.assertEqual(ex[3]["fields"], ["A", "B", "C", "D"])
            pairs = R.pairs_of(fam, "mt")
            self.assertEqual(pairs[0]["change"], ["A", "C", "D"])
            self.assertEqual(pairs[0]["stay"], ["B"])
            # a model that ignores the cutoff: the leak cell is wrong on A, C and D, and right on B
            ignore = {e["id"]: M.answers(c["records"], None, "2000", c["then"], "tenure") for e, c in zip(ex, fam)}
            row = R.fam_rows(ex, ignore)[0]
            self.assertEqual([row[k] for k in R.CELLS], [True, True, True, not after])
            self.assertEqual(row.get("leaked"), (3, 3) if after else None)
            self.assertEqual(row["preserve_T1"], (1, 1) if not after else (1, 4))
            if after:  # scope, then answer: the rewrite of the leak cell is the cell without the late records
                self.assertEqual(R.view_prompt(c11, ["F3", "F4"], keep_cutoff=True), R.instruction(c10) + "\n\n" + c10["text"])
                self.assertIn('{"late": ["F3"]}', R.scope_prompt(c11))

    def test_reasons_for_leaving_a_family_out(self):
        cells = source(True)
        cells["C11"] = dict(cells["C11"], gold="F1")
        self.assertEqual(M.family(cells, "multi_tenure", "m1", Random(0)), "rule_disagrees_with_source")
        cells = source(True)
        same = [dict(r, start="1985") if r["id"] == "F2" else r for r in RECORDS]
        for c in cells.values():
            c["records"] = [r for r in same if r["id"] in {x["id"] for x in c["records"]}]
        self.assertEqual(M.family(cells, "multi_tenure", "m1", Random(0)), "two_records_start_together")

    @unittest.skipUnless((ROOT / "data/processed/real/multi_statute/test.jsonl").exists(), "the multi sets are not built here")
    def test_built_files_validate(self):
        self.assertEqual(M.validate(ROOT / "data/processed/real"), [])


class VariantTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(R.parse_variant("v2"), (R.V2, R.V2 + R.EVAL_ONLY, None))
        self.assertEqual(R.parse_variant("v1"), (R.V1, R.V1, None))
        self.assertEqual(R.parse_variant("rc"), (("rc",), ("rc",), None))
        self.assertEqual(R.parse_variant("f50"), (R.V0, R.V0, 50))
        kinds, tests, families = R.parse_variant("v3-no-ms-no-mt-f50")
        self.assertEqual((kinds, families), (R.V2, 50))
        self.assertEqual(tests, R.V3 + R.EVAL_ONLY)  # the held-out kinds are still tested
        for bad in ("v9", "rk", "v3-no-xx", "v3-with-rj", "rc-no-rc"):
            with self.assertRaises(SystemExit):
                R.parse_variant(bad)


if __name__ == "__main__":
    unittest.main()

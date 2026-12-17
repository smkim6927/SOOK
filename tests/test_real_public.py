"""SOOK-Real from published datasets: TimeQA periods and KoLEG provisions in the 2x2."""
import importlib.util
import json
from pathlib import Path
from random import Random
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_real_public", ROOT / "scripts" / "build_real_public.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
R = P.R

ITEM = {"index": "/wiki/Ada_Example#P54", "type": "P54", "questions": [
    [["1985", "1989"], [{"answer": "Port F.C"}, {"answer": "National team"}]],
    [["1989", "1991"], [{"answer": "Pahang FA"}]],
    [["1991", "1994"], [{"answer": ""}]],  # nothing annotated: no record
    [["May 1994", "1996"], [{"answer": "Pahang FA"}]],  # the same value: no new record
    [["1996", "2001"], [{"answer": "Stock Exchange of Thailand FC"}]],
]}
RELATIONS = {"P54": {"meaning": "member of sports team", "template": ["Which team did $1 play for $4?"]}}


def unit(texts):
    info = {"법령명": "예시법", "조 번호": "29의2", "항 번호": "①", "호 번호": "3."}
    return {"info": info, "versions": {start: (end, text) for start, end, text in texts}}


class TenureTests(unittest.TestCase):
    def families(self):
        out = {}
        for seed in range(40):
            fam = P.tenure_family(ITEM, RELATIONS, Random(seed), "f")
            out[fam[3]["after_cutoff"]] = fam
        return out

    def test_both_placements_follow_the_stated_rule(self):
        fams = self.families()
        self.assertEqual(set(fams), {True, False})
        for after, fam in fams.items():
            c00, c01, c10, c11 = fam
            self.assertTrue(all(P.rule(c) == c["gold"] for c in fam))
            self.assertEqual([r["text"] for r in c11["records"]][-1], "Stock Exchange of Thailand FC")
            self.assertEqual(len(c11["records"]), 3)  # the empty period and the repeated value are not records
            self.assertEqual(c00["gold"], c10["gold"])
            self.assertEqual(c11["gold"] != c01["gold"], after)
            self.assertEqual(R.late_records(c11), c11["late_records"])
            self.assertEqual(bool(c11["late_records"]), after)
            self.assertIn("Which team did Ada Example play for in ", c11["text"])
            self.assertIn("Use only records that start in or before ", c11["text"])
            self.assertNotIn("Use only records", c01["text"])
            self.assertEqual(R.text(c11), c11["text"])
            if after:
                self.assertEqual(R.view_prompt(c11, c11["late_records"], keep_cutoff=True), R.instruction(c10) + "\n\n" + c10["text"])
                self.assertIn('{"late": ["F3"]}', R.scope_prompt(c11))

    def test_reasons_for_leaving_an_item_out(self):
        self.assertEqual(P.tenure_family(dict(ITEM, type="P0"), RELATIONS, Random(0), "f"), "relation_without_template")
        one = dict(ITEM, questions=ITEM["questions"][:1])
        self.assertEqual(P.tenure_family(one, RELATIONS, Random(0), "f"), "fewer_than_two_dated_facts")


class KolegTests(unittest.TestCase):
    def test_provision_name_and_cells(self):
        u = unit([("2011-10-26", "2021-01-20", "처음 글"), ("2021-01-21", "2025-02-04", "고친 글"), ("2025-02-05", "9999-12-31", "다시 고친 글")])
        self.assertEqual(P.provision_name(u["info"]), "예시법 제29조의2 제1항 제3호")
        seen = set()
        for seed in range(40):
            fam = P.koleg_family(u, Random(seed), "k")
            c00, c01, c10, c11 = fam
            seen.add(c11["after_cutoff"])
            self.assertTrue(all(P.rule(c) == c["gold"] for c in fam))
            self.assertLessEqual(c11["target"], P.TODAY.isoformat())
            self.assertGreaterEqual(c11["target"], "2025-02-05")
            self.assertEqual(R.text(c11), c11["text"])
            self.assertIn("까지 시행된 기록만 사용한다.", c11["text"])
            self.assertEqual(R.late_records(c11), c11["late_records"])
        self.assertEqual(seen, {True, False})
        self.assertEqual(P.koleg_family(unit([("2011-10-26", "2021-01-20", "같은 글"), ("2021-01-21", "9999-12-31", "같은 글")]), Random(0), "k"),
                         "fewer_than_two_texts")

    @unittest.skipUnless((ROOT / "data/processed/real/tenure/test.jsonl").exists(), "the public sets are not built here")
    def test_built_files_validate(self):
        self.assertEqual(P.validate(ROOT / "data/processed/real"), [])
        m = json.loads((ROOT / "data/processed/real/tenure/manifest.json").read_text())
        self.assertEqual(m["splits"]["test"]["families"] * 4, m["splits"]["test"]["cases"])


if __name__ == "__main__":
    unittest.main()

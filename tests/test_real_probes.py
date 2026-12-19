"""SOOK-Real probes: a moved cutoff, shifted dates, the other date of a record, and long files."""
import importlib.util
from pathlib import Path
from random import Random
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_real_probes", ROOT / "scripts" / "build_real_probes.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
R = P.R

V = [{"id": "v1", "version_id": "a@1", "promulgated": "2001-03-01", "effective": "2001-07-01", "text": "one"},
     {"id": "v2", "version_id": "a@2", "promulgated": "2010-05-10", "effective": "2010-05-10", "text": "two"},
     {"id": "v3", "version_id": "a@3", "promulgated": "2016-01-28", "effective": "2016-04-29", "text": "three"}]
F = [{"id": "F1", "start": "1985", "label": "1985", "text": "Port"}, {"id": "F2", "start": "1989", "label": "May 1989", "text": "Pahang"},
     {"id": "F3", "start": "1996", "label": "1996", "text": "Exchange"}, {"id": "F4", "start": "1999", "label": "1999", "text": "Navy"}]


def statute(cutoff, key="a1", law="법"):
    """Source cells of a statute family whose newest version v3 is toggled."""
    full = {"family_id": f"s-{key}", "law": law, "kind": "법률", "article": f"{law} {key}", "article_key": key,
            "target": "2021-01-14", "cutoff": cutoff, "records": V, "shown_text_differs": True}
    fam = P.family(full, ["v3"], f"s-{key}", {})
    return {c["variant"]: c for c in fam}


def tenure(cutoff, toggled):
    full = {"family_id": "t1", "task": "tenure", "subject": "Ada Example", "relation": "employer", "target": "2000",
            "question": "Who did Ada Example work for in 2000?", "cutoff": cutoff, "records": F}
    return {c["variant"]: c for c in P.family(full, toggled, "t1", {})}


class ProbeTests(unittest.TestCase):
    def test_stay_keeps_every_gold_and_cross_changes_sides(self):
        for cells, lo, hi in ((statute("2013-10-26"), "2010-05-10", "2016-01-27"), (statute("2018-02-02"), "2016-01-28", "2021-01-14")):
            for seed in range(20):
                fam = P.moved_family(cells, "stay", Random(seed), "x")
                cut = fam[3]["cutoff"]
                self.assertTrue(lo <= cut <= hi and cut != cells["C11"]["cutoff"], cut)
                self.assertEqual([c["gold"] for c in fam], [cells[v]["gold"] for v in R.CELLS])
                self.assertEqual(fam[3]["late_records"], cells["C11"]["late_records"])
                fam = P.moved_family(cells, "cross", Random(seed), "x")
                self.assertNotEqual(fam[3]["gold"], cells["C11"]["gold"])
                self.assertNotEqual(bool(fam[3]["late_records"]), bool(cells["C11"]["late_records"]))
                self.assertEqual(fam[3]["meta"]["origin"], "s-a1")

    def test_years_cross_only_where_there_is_room(self):
        after = tenure("1990", ["F3", "F4"])  # 1989 <= cutoff < 1996: stay within 1989..1995, cross to 1999..2000
        self.assertEqual((after["C11"]["gold"], after["C11"]["late_records"], after["C11"]["leak_answer"]), ("F2", ["F3", "F4"], "F4"))
        for seed in range(20):
            stay, cross = (P.moved_family(after, p, Random(seed), "x") for p in ("stay", "cross"))
            self.assertIn(stay[3]["cutoff"], [str(y) for y in range(1989, 1996) if y != 1990])
            self.assertIn(cross[3]["cutoff"], ("1999", "2000"))
            self.assertEqual((cross[3]["gold"], cross[3]["late_records"]), ("F4", []))
        tight = tenure("1999", ["F4"])  # before: the only years that keep F4 are 1999 and 2000
        self.assertEqual(P.moved_family(tight, "stay", Random(0), "x")[3]["cutoff"], "2000")
        self.assertIn(P.moved_family(tight, "cross", Random(0), "x")[3]["cutoff"], ("1996", "1997", "1998"))

    def test_shift_moves_every_date_and_no_gold(self):
        cells = statute("2013-10-26")
        out = P.moved_family(cells, "shiftout", Random(1), "x", (1961, 2027))
        n = out[3]["meta"]["years"]
        self.assertGreater(min(P.years_of(out[3])), 2027)
        self.assertEqual(out[3]["records"][2]["effective"], f"{2016 + n}-04-29")
        self.assertEqual((out[3]["cutoff"], out[3]["target"]), (f"{2013 + n}-10-26", f"{2021 + n}-01-14"))
        self.assertEqual([c["gold"] for c in out], [cells[v]["gold"] for v in R.CELLS])
        inside = P.moved_family(cells, "shiftin", Random(1), "x", (1961, 2027))
        self.assertTrue(1961 <= min(P.years_of(inside[3])) and max(P.years_of(inside[3])) <= 2027 and abs(inside[3]["meta"]["years"]) >= 3)
        self.assertEqual(P.moved_family(cells, "shiftin", Random(1), "x", (2000, 2022)), "no_shift_fits")
        t = P.moved_family(tenure("1990", ["F3", "F4"]), "shiftout", Random(1), "x", (1140, 2021))
        n = t[3]["meta"]["years"]
        self.assertEqual(t[3]["records"][1]["label"], f"May {1989 + n}")
        self.assertTrue(t[3]["question"].endswith(f" in {2000 + n}?") and f"from May {1989 + n}: Pahang" in t[3]["text"])

    def test_role_twins_read_one_file_two_ways(self):
        pro, eff = P.role_families(statute("2013-10-26"), Random(3), "r1")
        cut = pro[3]["cutoff"]
        self.assertTrue("2016-01-28" <= cut < "2016-04-29" and cut == eff[3]["cutoff"])
        self.assertEqual((pro[3]["gold"], pro[3]["late_records"], pro[3]["leak_answer"]), ("v3", [], None))
        self.assertEqual((eff[3]["gold"], eff[3]["late_records"], eff[3]["leak_answer"]), ("v2", ["v3"], "v3"))
        self.assertEqual(pro[3]["text"].replace("공포된", "시행된"), eff[3]["text"])
        self.assertEqual(R.scope_rule(eff[3])["by"], "effective")
        same_day = statute("2013-10-26")
        for c in same_day.values():  # a version in force on the day it is promulgated leaves no such cutoff
            c["records"] = [dict(r, effective=r["promulgated"]) if r["id"] == "v3" else r for r in c["records"]]
        self.assertEqual(P.role_families(same_day, Random(3), "r1"), "no_day_between_promulgation_and_effect")

    def test_long_file(self):
        cells = statute("2013-10-26", "a2")
        others = [statute("2013-10-26", k)["C11"] for k in ("a1", "a3", "a4")]
        fam = P.long_family(cells, others, 4, "l1")
        c11, c10 = fam[3], fam[2]
        self.assertEqual((c11["asked"], c11["gold"], c11["leak_answer"]), ("B", "B2", "B3"))
        self.assertEqual(c11["late_records"], ["A3", "B3", "C3", "D3"])  # the cutoff holds for every article
        self.assertEqual(c10["late_records"], ["A3", "C3", "D3"])
        self.assertIsNone(c10["leak_answer"])  # late records of other articles do not move the answer
        self.assertIn("2021-01-14에 [B] 조문에 적용되는 판본은?", c11["text"])
        self.assertEqual(R.view_prompt(c11, c11["late_records"], keep_cutoff=True).count("3: 공포"), 0)
        self.assertEqual(R.rule_late(c11, R.read_rule(R.scope_rule(c11), c11)), c11["late_records"])
        ex = R.example(dict(c11, task="long"), "rl")  # scored under the label of the article asked about
        self.assertEqual((ex["gold"], ex["negatives"][0]["outputs"]), ({"B": "B2"}, {"B": "B3"}))

    def test_reasons(self):
        cells = statute("2013-10-26")
        swapped = dict(cells["C11"], records=[V[0], dict(V[1], effective="2017-01-01"), V[2]])
        self.assertEqual(P.family(swapped, ["v3"], "x", {}), "records_not_in_order")
        self.assertEqual(P.family(dict(cells["C11"], cutoff="2000-01-01"), ["v3"], "x", {}), "a_cell_has_no_answer")

    def test_built_files_validate(self):
        real = ROOT / "data/processed/real"
        if not P.probe_files(real):
            self.skipTest("no probe files here")
        self.assertEqual(P.validate(real), [])


if __name__ == "__main__":
    unittest.main()

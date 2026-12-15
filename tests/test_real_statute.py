"""SOOK-Real/statute: the four cells and both cutoff placements on a tiny hand-made history."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_real_statute as rs  # noqa: E402


def version(n, promulgated, effective, text, status="in_force", ambiguous=False):
    return {"version_id": f"시험법/법률:제1조@{n}", "article_key": "시험법/법률:제1조", "family": "시험법",
            "kind": "법률", "number": "제1조", "title": "목적", "status": status, "text": text,
            "text_hash": rs.digest(text), "promulgated": promulgated, "lo": effective, "hi": effective,
            "effective_from": None if ambiguous else effective, "ambiguous_effective": ambiguous}


# v1 enacted 2018, v2 amended (P 2019-12-01, E 2020-01-01), v3 amended (P 2020-12-01, E 2021-01-01)
HISTORY = [version(1, "2018-01-01", "2018-07-01", "가" * 500),
           version(2, "2019-12-01", "2020-01-01", "나"),
           version(3, "2020-12-01", "2021-01-01", "다")]


class RealStatuteTest(unittest.TestCase):
    def cells(self, placement, index=1):
        family, reason = rs.build_family(HISTORY, index, placement)
        self.assertIsNone(reason)
        return family, {c["variant"]: c for c in rs.make_cases(family, "t", 1)}

    def test_family_dates_and_records(self):
        family, cells = self.cells(rs.BEFORE)
        # in force 2020-01-01 .. 2021-01-01 -> midpoint; v3 is promulgated after d and never shown
        self.assertEqual(family["target"], "2020-07-02")
        self.assertEqual([r["id"] for r in cells["C01"]["records"]], ["v1", "v2"])
        self.assertEqual([r["id"] for r in cells["C00"]["records"]], ["v1"])
        self.assertEqual(len(cells["C01"]["records"][0]["text"]), 400)
        self.assertEqual(cells["C01"]["case_id"], "real-statute-t-1-C01")

    def test_cutoff_before_promulgation(self):
        family, cells = self.cells(rs.BEFORE)
        self.assertEqual(family["cutoff"], "2018-12-16")  # midpoint of 2018-01-01 .. 2019-12-01
        self.assertTrue("2018-01-01" < family["cutoff"] < "2019-12-01")
        self.assertEqual({k: c["gold"] for k, c in cells.items()},
                         {"C00": "v1", "C01": "v2", "C10": "v1", "C11": "v1"})
        self.assertEqual({k: c["after_cutoff"] for k, c in cells.items()},
                         {"C00": False, "C01": False, "C10": False, "C11": True})
        self.assertEqual({k: c["late_records"] for k, c in cells.items()},
                         {"C00": [], "C01": [], "C10": [], "C11": ["v2"]})
        self.assertEqual({k: c["leak_answer"] for k, c in cells.items()},
                         {"C00": None, "C01": None, "C10": None, "C11": "v2"})
        self.assertEqual({k: c["cutoff"] for k, c in cells.items()},
                         {"C00": None, "C01": None, "C10": "2018-12-16", "C11": "2018-12-16"})
        self.assertEqual(cells["C11"]["gold_version_id"], "시험법/법률:제1조@1")
        self.assertEqual(json.loads(cells["C11"]["answer"]), {"version": "v1"})

    def test_cutoff_after_promulgation(self):
        family, cells = self.cells(rs.AFTER)
        self.assertEqual(family["cutoff"], "2019-12-16")  # P + (E - P) / 2
        self.assertTrue("2019-12-01" <= family["cutoff"] < family["target"])
        self.assertEqual({k: c["gold"] for k, c in cells.items()},
                         {"C00": "v1", "C01": "v2", "C10": "v1", "C11": "v2"})
        for cell in cells.values():
            self.assertFalse(cell["after_cutoff"])
            self.assertEqual(cell["late_records"], [])
            self.assertIsNone(cell["leak_answer"])
        self.assertEqual(cells["C11"]["gold_version_id"], "시험법/법률:제1조@2")

    def test_independent_gold_agrees(self):
        for placement in (rs.BEFORE, rs.AFTER):
            for index in (1, 2):
                family, cells = self.cells(placement, index)
                self.assertTrue(rs.gold_agrees(list(cells.values())))
        records = [{"id": "v1", "promulgated": "2018-01-01", "effective": "2018-07-01"},
                   {"id": "v2", "promulgated": "2019-12-01", "effective": "2020-01-01"}]
        self.assertEqual(rs.independent_gold(records, "2020-03-01"), "v2")
        self.assertEqual(rs.independent_gold(records, "2020-03-01", "2019-11-30"), "v1")
        self.assertEqual(rs.independent_gold(records, "2019-12-15"), "v1")  # promulgated, not yet effective
        self.assertIsNone(rs.independent_gold(records, "2018-03-01"))

    def test_open_ended_and_text(self):
        family, cells = self.cells(rs.BEFORE, 2)
        self.assertEqual(family["target"], "2021-01-31")  # E + 30 days, no later version
        text = cells["C11"]["text"]
        self.assertIn("조문: 시험법 법률 제1조(목적)", text)
        self.assertIn("v2: 공포 2019-12-01, 시행 2020-01-01: 나", text)
        self.assertIn("v3: 공포 2020-12-01, 시행 2021-01-01: 다", text)
        self.assertTrue(text.endswith(f"2021-01-31에 적용되는 판본은?\n{family['cutoff']}까지 공포된 기록만 사용한다."))
        self.assertTrue(cells["C01"]["text"].endswith("2021-01-31에 적용되는 판본은?"))
        self.assertNotIn("v3:", cells["C00"]["text"])

    def test_drops(self):
        self.assertEqual(rs.build_family(HISTORY, 0)[1], "no_previous_version")
        ambiguous = [HISTORY[0], version(2, "2019-12-01", "2020-01-01", "나", ambiguous=True)]
        self.assertEqual(rs.build_family(ambiguous, 1)[1], "new_effective_ambiguous")
        tight = [HISTORY[0], version(2, "2018-01-02", "2019-01-01", "나")]
        self.assertEqual(rs.build_family(tight, 1, rs.BEFORE)[1], "no_room_before_promulgation")
        self.assertIsNone(rs.build_family(tight, 1, rs.AFTER)[1])
        crowded = [HISTORY[0], HISTORY[1], version(3, "2019-12-20", "2021-01-01", "다")]
        self.assertEqual(rs.build_family(crowded, 1, rs.BEFORE)[1], "other_version_in_window")
        deleted = [HISTORY[0], version(2, "2019-12-01", "2020-01-01", "삭제", status="deleted")]
        self.assertEqual(rs.build_family(deleted, 1)[1], "new_not_in_force")

    def test_placement_is_deterministic(self):
        ids = [f"real-statute:x@{n}" for n in range(200)]
        first = [rs.placement_of(i) for i in ids]
        self.assertEqual(first, [rs.placement_of(i) for i in ids])
        self.assertTrue(60 < first.count(rs.BEFORE) < 140)


if __name__ == "__main__":
    unittest.main()

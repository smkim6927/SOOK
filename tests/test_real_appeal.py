"""Tests for scripts/build_real_appeal.py (SOOK-Real/appeal)."""
from datetime import date
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_real_appeal as ra  # noqa: E402


def make_md(case_no, sdate, lower_line, jumun, name="손해배상(기)[테스트 사건]", serial="1", court="대법원"):
    return (
        f"---\n판례일련번호: '{serial}'\n사건번호: {case_no}\n사건명: {name}\n법원명: {court}\n"
        f"법원등급: 대법원\n사건종류: 민사\n출처: https://www.law.go.kr/LSW/precInfoP.do?precSeq={serial}\n"
        f"첨부파일: []\n선고일자: '{sdate}'\n---\n\n# 제목\n\n## 판결요지\n\n요지는 포함되면 안 된다.\n\n"
        f"## 판례내용\n\n【원고, 상고인】 원고\n【원심판결】 {lower_line}\n【주    문】\n  {jumun}\n\n"
        "【이 유】 상고이유를 판단한다. 이유는 포함되면 안 된다.\n"
    )


class JumunClassification(unittest.TestCase):
    CASES = [
        ("원심판결을 파기하고, 사건을 서울고등법원에 환송한다.", "reversed"),
        ("원판결을 파기 하고 사건을 대구고등법원으로 이송한다.", "reversed"),
        ("원심판결을 파기한다. 제1심판결을 취소하고, 이 사건 소를 각하한다. 소송총비용은 원고가 부담한다.", "reversed"),
        ("원심판결과 제1심판결을 모두 파기한다. 피고인을 징역 1년에 처한다.", "reversed"),
        ("상고를 기각한다. 상고비용은 피고가 부담한다.", "affirmed"),
        ("상고를 모두 기각한다 상고비용은 원고들의 부담으로 한다", "affirmed"),
        ("피고의 상고와 원고의 부대상고를 모두 기각한다. 상고비용은 각자 부담한다.", "affirmed"),
        ("상고를 기각한다. 상고 후의 구금일수 중 90일을 본형에 산입한다.", "affirmed"),
        ("원심판결 중 피고 패소 부분을 파기하고, 이 부분 사건을 서울고등법원에 환송한다. 나머지 상고를 기각한다.", "other"),
        ("원심판결의 피고인 2에 대한 부분을 파기하고, 이 부분 사건을 환송한다.", "other"),
        ("상고를 각하한다. 상고비용은 피고가 부담한다.", "other"),
        ("원심판결을 파기하고, 사건을 서울고등법원에 환송한다. 피고의 부대상고를 기각한다.", "other"),
        ("피고 1의 상고를 각하한다. 나머지 피고들의 상고를 기각한다.", "other"),
        ("원심판결의 주문 제1항 중 '100원'을 '200원'으로 경정한다. 상고를 기각한다.", "other"),
        ("원고의 나머지 상고를 기각한다.", "other"),
        ("재항고를 기각한다.", "other"),
        ("", "other"),
    ]

    def test_classes(self):
        for jumun, want in self.CASES:
            with self.subTest(jumun=jumun):
                self.assertEqual(ra.classify_jumun(jumun)[0], want)

    def test_reasons(self):
        self.assertEqual(ra.classify_jumun(self.CASES[8][0])[1], "partial_reversal")
        self.assertEqual(ra.classify_jumun(self.CASES[10][0])[1], "dismissed_inadmissible")
        self.assertEqual(ra.classify_jumun(self.CASES[11][0])[1], "mixed")
        self.assertEqual(ra.classify_jumun(self.CASES[13][0])[1], "correction")


class LowerLine(unittest.TestCase):
    def test_modern(self):
        lo, why = ra.parse_lower_line(" 서울고법 2025. 6. 13. 선고 2024누60833 판결 ")
        self.assertIsNone(why)
        self.assertEqual(lo, {"court": "서울고법", "date": date(2025, 6, 13), "case_no": "2024누60833"})

    def test_compact_date_and_branch(self):
        lo, _ = ra.parse_lower_line("서울고등법원 1990.4.20. 선고 89노3754 판결")
        self.assertEqual((lo["court"], lo["date"], lo["case_no"]), ("서울고등법원", date(1990, 4, 20), "89노3754"))
        lo, _ = ra.parse_lower_line("광주고법 2015. 1. 7. 선고 (제주)2014노124 판결")
        self.assertEqual((lo["court"], lo["case_no"]), ("광주고법", "(제주)2014노124"))
        lo, _ = ra.parse_lower_line("서울서부지법 2015. 5. 15. 선고 2015노43, 2015초기100 판결")
        self.assertEqual(lo["case_no"], "2015노43, 2015초기100")

    def test_old_two_tier_is_one_dated_ruling(self):
        lo, _ = ra.parse_lower_line("제1심 서울민사지방, 제2심 서울고등 1970. 10. 19. 선고 69나3489 판결")
        self.assertEqual((lo["court"], lo["date"]), ("서울고등", date(1970, 10, 19)))

    def test_rejections(self):
        for line, why in [
            ("", "lower_line_empty"),
            ("제1심 서울지방법원, 제2심 서울고등법원", "lower_no_date"),
            ("서울고법 2020. 1. 10. 선고 2019나1 판결, 서울고법 2021. 2. 3. 선고 2020나2 판결", "lower_multiple"),
            ("서울민사지방법원 1980.9.11. 고지 80라83 결정", "lower_unparsed"),
            ("서울고법 2020. 2. 30. 선고 2019나1 판결", "lower_bad_date"),
        ]:
            with self.subTest(line=line):
                self.assertEqual(ra.parse_lower_line(line), (None, why))


class Families(unittest.TestCase):
    REV = make_md("2025두34494", "2025-12-04", "서울고법 2025. 6. 13. 선고 2024누60833 판결",
                  "원심판결을 파기하고, 사건을 서울고등법원에 환송한다.")
    AFF = make_md("2025다1", "2025-12-04", "서울고법 2025. 6. 13. 선고 2024나5 판결",
                  "상고를 기각한다.\n  상고비용은 피고가 부담한다.", serial="2")

    def cells(self, md):
        fam, why = ra.extract_family(md, "민사")
        self.assertIsNone(why)
        return fam, {c["variant"]: c for c in ra.build_cells(fam, "real-appeal-test-00001")}

    def test_reversed_family(self):
        fam, c = self.cells(self.REV)
        self.assertEqual(fam["outcome_class"], "reversed")
        self.assertEqual(fam["case_name"], "손해배상(기)")
        self.assertEqual(fam["cutoff"], date(2025, 9, 8))
        self.assertEqual([c[k]["gold"] for k in ra.CELLS], ["stands", "set_aside", "stands", "stands"])
        self.assertEqual([c[k]["leak_answer"] for k in ra.CELLS], [None, None, None, "set_aside"])
        self.assertEqual([c[k]["cutoff"] for k in ra.CELLS], [None, None, "2025-09-08", "2025-09-08"])
        self.assertEqual([c[k]["late_records"] for k in ra.CELLS], [[], ["R2"], [], ["R2"]])
        self.assertEqual(c["C11"]["case_id"], "real-appeal-test-00001-C11")
        self.assertEqual(c["C11"]["text"], "\n".join([
            "R1: 서울고법 2025. 6. 13. 선고 2024누60833 판결.",
            "R2: 대법원 2025. 12. 4. 선고 2025두34494 판결. 주문: 원심판결을 파기하고, 사건을 서울고등법원에 환송한다.",
            "사건명: 손해배상(기)",
            "2025. 9. 8.까지 선고된 판결만 사용한다.",
            "질의 시점 기준으로 원심판결(R1)은 유지되는가?",
        ]))
        self.assertNotIn("R2", c["C10"]["text"])
        self.assertNotIn("까지 선고된", c["C01"]["text"])
        self.assertEqual(json.loads(c["C01"]["answer"]), {"lower_ruling": "set_aside"})
        for cell in c.values():
            self.assertNotIn("요지", cell["text"])
            self.assertNotIn("이유", cell["text"])
            self.assertTrue(cell["after_cutoff"])

    def test_affirmed_family(self):
        fam, c = self.cells(self.AFF)
        self.assertEqual(fam["outcome_class"], "affirmed")
        self.assertEqual({c[k]["gold"] for k in ra.CELLS}, {"stands"})
        self.assertEqual({c[k]["leak_answer"] for k in ra.CELLS}, {None})
        self.assertIn("주문: 상고를 기각한다. 상고비용은 피고가 부담한다.", c["C01"]["records"][1]["text"])

    def test_exclusions(self):
        def why(**kw):
            base = dict(case_no="2025다1", sdate="2025-12-04", lower_line="서울고법 2025. 6. 13. 선고 2024나5 판결",
                        jumun="상고를 기각한다.")
            base.update(kw)
            return ra.extract_family(make_md(**base), "민사")[1]

        self.assertEqual(why(jumun="원심판결 중 원고 패소 부분을 파기하고, 이 부분 사건을 환송한다."), "jumun_partial_reversal")
        self.assertEqual(why(lower_line="서울고법 2025. 12. 3. 선고 2024나5 판결"), "dates_too_close_or_inverted")
        self.assertEqual(why(court="서울고등법원"), "not_supreme_court")
        self.assertEqual(why(jumun="상고를 각하한다."), "jumun_dismissed_inadmissible")

    def test_build_and_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, out = Path(tmp) / "repo", Path(tmp) / "out"
            d = repo / "민사" / "대법원"
            d.mkdir(parents=True)
            (d / "대법원_2025-12-04_2025두34494.md").write_text(self.REV, encoding="utf-8")
            (d / "대법원_2025-12-04_2025다1.md").write_text(self.AFF, encoding="utf-8")
            (d / "대법원_2019-05-10_2018다9.md").write_text(
                make_md("2018다9", "2019-05-10", "부산고법 2018. 11. 2. 선고 2018나3 판결", "상고를 기각한다.", serial="3"),
                encoding="utf-8")
            manifest = ra.build(repo, out)
            self.assertEqual(manifest["splits"]["test"]["families"], {"affirmed": 1, "reversed": 1})
            # train has an affirmed family but no reversed one -> balanced away
            self.assertEqual(manifest["splits"]["train"]["families_total"], 0)
            self.assertEqual(ra.validate(out), (2, []))
            first = (out / "test.jsonl").read_bytes()
            ra.build(repo, out)
            self.assertEqual(first, (out / "test.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main()

"""SOOK-Case citation parsing: the court's version citation, the statute and kind it names."""
import importlib.util
import unittest

spec = importlib.util.spec_from_file_location("build_sook_case", "scripts/build_sook_case.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)


class CitationTests(unittest.TestCase):
    def test_citations(self):
        text = ("구 지방세법(2010. 3. 31. 법률 제10221호로 전부개정되기 전의 것, 이하 '법'이라 한다) 제111조 제1항과 "
                "구 소득세법 시행령(2012. 2. 2. 대통령령 제23588호로 개정되기 전의 것) 제155조의2 및 "
                "구 부가가치세법 시행규칙(2013. 6. 28. 기획재정부령 제355호로 전부개정되기 전의 것)")
        got = [(B.family_kind(m.group("name")), m.group("kind"), m.group("no"), m.group("art"), m.group("br"))
               for m in B.CITE.finditer(text)]
        self.assertEqual(got, [(("지방세법", "법률"), "법률", "10221", "111", None),
                               (("소득세법", "시행령"), "대통령령", "23588", "155", "2"),
                               (("부가가치세법", "시행규칙"), "기획재정부령", "355", None, None)])
        self.assertEqual(B.KIND.get("기획재정부령", "시행규칙"), "시행규칙")

    def test_meta(self):
        head = "---\n판례일련번호: '83471'\n사건번호: 2003두13236\n법원명: 대법원\n선고일자: 2004-09-24\n---\n# x"
        m = B.meta(head)
        self.assertEqual((m["serial"], m["case_no"], m["court"], m["date"]), ("83471", "2003두13236", "대법원", "2004-09-24"))


spec2 = importlib.util.spec_from_file_location("sook_case", "scripts/sook_case.py")
S = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(S)


class ExtractionCheckTests(unittest.TestCase):
    def test_mask(self):
        text = ("적용되는 구 지방세특례제한법(2023. 3. 14. 법률 제19232호로 개정되기 전의 것) 제85조의2와 "
                "지방재정법 시행령(위 대통령령 제17636호로 개정된 것) 제10조, 구청장이 한 처분")
        m = S.mask(text)
        self.assertNotIn("19232", m)
        self.assertNotIn("17636", m)
        self.assertIn("적용되는 지방세특례제한법 제85조의2", m)
        self.assertIn("구청장", m)  # only the "구" before a statute name goes
        self.assertEqual(S.leftover(text), 0)

    def test_check_row(self):
        row = {"applied_from": "2015-01-01", "applied_until": "2016-01-01"}
        text = "원고는 2015. 3. 2. 취득세를 신고하였다. 피고는 2016. 5. 1. 이 사건 처분을 하였다."
        ev = [{"date": "2015-03-02", "event": "신고", "quote": "원고는 2015. 3. 2. 취득세를 신고하였다."},
              {"date": "2016-05-01", "event": "처분", "quote": "피고는 2016. 5. 1. 이 사건 처분을 하였다."}]
        self.assertEqual(S.check_row(row, {"events": ev, "anchor": 0}, text)["status"], "consistent")
        self.assertEqual(S.check_row(row, {"events": ev, "anchor": 1}, text)["status"], "inconsistent")
        made_up = ev + [{"date": "2015-06-01", "event": "x", "quote": "판결문에 없는 문장 2015. 6. 1."}]
        self.assertEqual(S.check_row(row, {"events": made_up, "anchor": 2}, text)["status"], "anchor_not_in_text")
        wrong_day = [{"date": "2015-03-03", "event": "신고", "quote": "원고는 2015. 3. 2. 취득세를 신고하였다."}]
        self.assertEqual(S.check_row(row, {"events": wrong_day, "anchor": 0}, text)["status"], "anchor_not_in_text")
        self.assertEqual(S.check_row(row, None, text)["status"], "unparsed")
        self.assertEqual(S.check_row({**row, "applied_until": None}, {"events": ev, "anchor": 1}, text)["status"], "consistent")


class HistoryCheckTests(unittest.TestCase):
    def v(self, i, lo, hi, text, basis="main_clause"):
        return {"id": f"a@{i}", "lo": lo, "hi": hi, "text": text, "basis": basis, "promulgated": lo}

    def test_statuses(self):
        old = "① 기준은 10이다. ② 기한은 30일이다."
        mid = "① 기준은 10이다. ② 기한은 60일이다."
        new = "① 기준은 20이다. ② 기한은 60일이다."
        versions = [self.v(1, "2010-01-01", "2010-01-01", old), self.v(2, "2012-01-01", "2012-01-01", mid),
                    self.v(3, "2015-01-01", "2015-01-01", new)]
        row = {"applied": "a@2", "passage": "구 X법(…) 제5조 제1항에 따라", "citation": "구 X법(…) 제5조"}
        text = "피고는 2013. 5. 1. 처분하였다. 원고는 2011. 3. 2. 신청하였다."
        ev = lambda d, q: {"events": [{"date": d, "quote": q}], "anchor": 0}  # noqa: E731
        self.assertEqual(S.check_row(row, ev("2013-05-01", "피고는 2013. 5. 1. 처분하였다."), text, versions)["status"], "consistent")
        # 2011: v1 is in force; the cited paragraph 1 reads the same as in v2
        self.assertEqual(S.check_row(row, ev("2011-03-02", "원고는 2011. 3. 2. 신청하였다."), text, versions)["status"], "equivalent")
        row2 = {**row, "passage": "구 X법(…) 제5조 제2항에 따라"}
        self.assertEqual(S.check_row(row2, ev("2011-03-02", "원고는 2011. 3. 2. 신청하였다."), text, versions)["status"], "inconsistent")
        # an unparsed switch date leaves the earlier text possible
        shaky = versions[:2] + [self.v(3, "2013-01-01", None, new, basis="exception_unparsed")]
        self.assertEqual(S.check_row(row, ev("2013-05-01", "피고는 2013. 5. 1. 처분하였다."), text, shaky)["status"], "consistent_uncertain")

    def test_relative_dates(self):
        self.assertTrue(S.date_ok("1995-12-26", "대금 정산이 이루어진 같은 해 12. 26. 무렵"))
        self.assertTrue(S.date_ok("2011-06-30", "2011년 제1기 부가가치세"))
        self.assertFalse(S.date_ok("2011-06-29", "2011년 제1기 부가가치세"))


class ReviewSampleTests(unittest.TestCase):
    def test_pick_is_fixed_and_per_status(self):
        sheet = [{"id": f"r{i}", "status": "consistent" if i % 3 else "inconsistent"} for i in range(90)]
        a = S.pick_rows(sheet, {"consistent": 10, "inconsistent": 50})
        self.assertEqual(a, S.pick_rows(list(reversed(sheet)), {"consistent": 10, "inconsistent": 50}))
        self.assertEqual(sum(s["status"] == "consistent" for s in sheet if s["id"] in a), 10)
        self.assertEqual(sum(s["status"] == "inconsistent" for s in sheet if s["id"] in a), 30)  # all of them

    def test_rule_agreement_weights_by_status(self):
        def rows(status, n, reviewed, ok):
            return [{"status": status, "events_ok": ("Y" if k < ok else "N") if k < reviewed else "",
                     "anchor_ok": "Y" if k < reviewed else ""} for k in range(n)]
        verdicts = (rows("consistent", 200, 10, 10) + rows("consistent_uncertain", 20, 5, 5)
                    + rows("equivalent", 40, 4, 4) + rows("inconsistent", 100, 10, 5))
        for v in verdicts:
            v.setdefault("why_differs", "")
        strict, compatible, per = S.rule_agreement(verdicts)
        self.assertEqual(per["inconsistent"], (10, 5, 100))
        self.assertAlmostEqual(strict, 260 / (260 + 50))  # inconsistent: half of its 100 rows are extracted right
        self.assertAlmostEqual(compatible, strict)
        none = rows("consistent", 5, 0, 0) + rows("inconsistent", 5, 5, 5)
        for v in none:
            v["why_differs"] = ""
        self.assertIsNone(S.rule_agreement(none)[0])
        # of the 5 right inconsistent rows: 2 link errors (dropped), 2 unpinned (compatible), 1 transitional
        inc = [v for v in verdicts if v["status"] == "inconsistent" and S.both_y(v)]
        for v, tag in zip(inc, ("link", "link", "unpinned", "unpinned", "transitional")):
            v["why_differs"] = tag
        strict, compatible, _ = S.rule_agreement(verdicts)
        self.assertAlmostEqual(strict, 260 / (260 + 30))  # 100/10 * 3 valid rows
        self.assertAlmostEqual(compatible, (260 + 20) / (260 + 30))


class PromptV2Tests(unittest.TestCase):
    row = {"applied_from": "2015-01-01", "applied_until": "2016-01-01"}
    text = "원고는 2015. 3. 2. 취득세를 신고하였다. 2015 사업연도 법인세가 문제된다."

    def test_no_derived_dates(self):
        self.assertTrue(S.date_ok("2011-06-30", "2011년 제1기 부가가치세"))  # v1 accepted a period's last day
        self.assertFalse(S.date_ok("2011-06-30", "2011년 제1기 부가가치세", derived=False))
        self.assertTrue(S.date_ok("1995-12-26", "같은 해 12. 26. 무렵", derived=False))
        derived = {"events": [{"date": "2015-12-31", "quote": "2015 사업연도 법인세가 문제된다."}], "anchor": 0}
        self.assertEqual(S.check_row(self.row, derived, self.text)["status"], "consistent")
        self.assertEqual(S.check_row(self.row, derived, self.text, prompt="v2")["status"], "anchor_not_in_text")

    def test_undated_events_abstain_and_not_applied(self):
        ev = [{"date": "2015-03-02", "quote": "원고는 2015. 3. 2. 취득세를 신고하였다."},
              {"date": None, "period": "2015 사업연도", "quote": "2015 사업연도 법인세가 문제된다."}]
        res = S.check_row(self.row, {"article_applied": True, "events": ev, "anchor": 0}, self.text, prompt="v2")
        self.assertEqual((res["status"], res["bad_events"]), ("consistent", []))  # the period event is fine
        on_period = {"article_applied": True, "events": ev, "anchor": 1}
        self.assertEqual(S.check_row(self.row, on_period, self.text, prompt="v2")["status"], "no_anchor")
        abstain = {"article_applied": True, "events": ev, "anchor": None, "anchor_reason": "여러 기간"}
        self.assertEqual(S.check_row(self.row, abstain, self.text, prompt="v2")["status"], "no_anchor")
        other = {"article_applied": False, "events": ev, "anchor": 0}
        self.assertEqual(S.check_row(self.row, other, self.text, prompt="v2")["status"], "not_applied")

    def test_sheets_and_previous_columns(self):
        import argparse
        import csv
        import tempfile
        from pathlib import Path
        a = argparse.Namespace(model="google/x-pro", extractions=None, prompt="v2")
        self.assertEqual(S.review_file(a).name, "review-google_x-pro-v2.csv")
        self.assertEqual(S.review_file(argparse.Namespace(model="g/y", extractions=None, prompt="v1")).name, "review.csv")
        self.assertEqual(S.extraction_file("g/y", "v2").name, "extract-g_y-v2.jsonl")
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "review.csv"
            with old.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["id", "pick", "status", "anchor_date", "events_ok", "anchor_ok",
                                                  "why_differs", "note"])
                w.writeheader()
                w.writerow({"id": "a", "pick": "1", "status": "consistent", "anchor_date": "2015-12-31",
                            "events_ok": "N", "anchor_ok": "Y", "why_differs": "", "note": "말일 환산"})
                w.writerow({"id": "b", "pick": "", "status": "no_anchor", "anchor_date": "", "events_ok": "",
                            "anchor_ok": "", "why_differs": "", "note": ""})
            self.assertEqual(S.picked_ids(old), {"a"})
            sheet = [{"id": "a"}, {"id": "c"}]
            S.add_previous(sheet, old)
            self.assertEqual((sheet[0]["prev_events_ok"], sheet[0]["prev_note"]), ("N", "말일 환산"))
            self.assertEqual(sheet[1]["prev_status"], "")


if __name__ == "__main__":
    unittest.main()

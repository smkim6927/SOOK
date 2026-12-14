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


if __name__ == "__main__":
    unittest.main()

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


if __name__ == "__main__":
    unittest.main()

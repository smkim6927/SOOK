"""Offline checks for the legalize-kr statute timeline builder and task generators."""
from datetime import date
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from benchmarks.kr_law import corpus as kc
from benchmarks.kr_law import tasks as kt


def frontmatter(title, mst, kind, prom, no, eff):
    return (f"---\n제목: {title}\n법령MST: {mst}\n법령ID: '000001'\n법령구분: {kind}\n소관부처:\n- 행정안전부\n"
            f"공포일자: {prom}\n공포번호: '{no}'\n시행일자: {eff}\n상태: 시행\n첨부파일:\n- 별표번호: '0001'\n"
            f"  별표구분: 별표\n---\n\n# {title}\n\n## 제1장 총칙\n\n")


def article(no, title, body):
    return f"##### {no} ({title})\n\n{body}\n\n"


LAW_V1 = {"제1조": ("목적", "이 법은 시험을 목적으로 한다."),
          "제2조": ("신청", "**①** 누구든지 허가를 신청할 수 있다."),
          "제3조": ("과태료", "위반한 자에게는 100만원 이하의 과태료를 부과한다.")}
BUCHIK_V1 = ("부칙 <제100호,2020.1.2>\n\n\n이 법은 공포 후 6개월이 경과한 날부터 시행한다. "
             "다만, 제3조는 2021년 1월 1일부터 시행한다.\n")


def law_text(mst, prom, no, eff, articles, buchik):
    body = "".join(article(k, t, b) for k, (t, b) in articles.items())
    return frontmatter("테스트법", mst, "법률", prom, no, eff) + body + "## 부칙\n\n" + buchik


class KrLawTimelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        repo = Path(cls.tmp.name)
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        law, decree = repo / "kr/테스트법/법률.md", repo / "kr/테스트법/시행령.md"
        law.parent.mkdir(parents=True)

        def commit(path, text, day, subject):
            path.write_text(text, encoding="utf-8")
            env = dict(os.environ, GIT_AUTHOR_DATE=f"{day}T12:00:00+09:00", GIT_COMMITTER_DATE=f"{day}T12:00:00+09:00")
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                            "-m", subject], check=True, env=env)

        buchik = BUCHIK_V1
        # v1 enactment: main = 공포 후 6개월 (2020-07-03), 제3조 exception 2021-01-01
        commit(law, law_text(1, "2020-01-02", 100, "2020-07-03", LAW_V1, buchik), "2020-01-02", "법률: 테스트법 (제정)")
        dec = (frontmatter("테스트법 시행령", 11, "대통령령", "2020-03-10", 500, "2020-07-03")
               + article("제1조", "신청 절차", "법 제2조에 따른 신청은 서면으로 한다.")
               + "## 부칙\n\n부칙 <제500호,2020.3.10>\n\n\n이 영은 2020년 7월 3일부터 시행한다.\n")
        commit(decree, dec, "2020-03-10", "대통령령: 테스트법 시행령 (제정)")
        # v2: 제2조 changed (immediate), 제4조 new with relative exception (공포 후 3개월 -> 2021-08-05)
        v2 = dict(LAW_V1)
        v2["제2조"] = ("신청", "**①** 누구든지 허가를 신청할 수 있다. <개정 2021.5.4>\n\n**②** 신청은 서면으로 한다. <신설 2021.5.4>")
        v2["제4조"] = ("보고", "행정청은 매년 보고한다.")
        buchik += ("\n부칙 <제200호,2021.5.4>\n\n\n이 법은 공포한 날부터 시행한다. "
                   "다만, 제4조의 개정규정은 공포 후 3개월이 경과한 날부터 시행한다.\n")
        commit(law, law_text(2, "2021-05-04", 200, "2021-05-04", v2, buchik), "2021-05-04", "법률: 테스트법 (일부개정)")
        # v3: unparseable exception for 제1조 (대통령령으로 정하는 날) -> ambiguous
        v3 = dict(v2)
        v3["제1조"] = ("목적", "이 법은 시험과 평가를 목적으로 한다. <개정 2021.6.1>")
        v3["제4조"] = ("보고", "행정청은 매년 국회에 보고한다. <개정 2021.6.1>")
        buchik += ("\n부칙 <제300호,2021.6.1>\n\n\n이 법은 2021년 9월 1일부터 시행한다. "
                   "다만, 제1조의 개정규정은 대통령령으로 정하는 날부터 시행한다.\n")
        commit(law, law_text(3, "2021-06-01", 300, "2021-09-01", v3, buchik), "2021-06-01", "법률: 테스트법 (일부개정)")
        # v4 (out of order): promulgated after v3, effective before it; sub-article exception for 제2조제3항
        v4 = dict(v3)
        v4["제3조"] = ("과태료", "위반한 자에게는 200만원 이하의 과태료를 부과한다. <개정 2021.7.1>")
        v4["제2조"] = ("신청", v3["제2조"][1] + "\n\n**③** 전자신청도 할 수 있다. <신설 2021.7.1>")
        buchik += ("\n부칙 <제400호,2021.7.1>\n\n\n제1조(시행일) 이 법은 공포한 날부터 시행한다. "
                   "다만, 제2조제3항의 개정규정은 2022년 1월 1일부터 시행한다.\n\n\n"
                   "제2조(적용례) 제3조의 개정규정은 이 법 시행 이후 위반행위부터 적용한다.\n")
        commit(law, law_text(4, "2021-07-01", 400, "2021-07-01", v4, buchik), "2021-07-01", "법률: 테스트법 (일부개정)")
        cls.repo = repo
        cls.corpus = kc.build_corpus(repo, ["테스트법"])
        cls.tl = cls.corpus.timelines

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def versions(self, number, kind="법률"):
        return self.tl[f"테스트법/{kind}:{number}"]

    def gold(self, number, day, observed=None, kind="법률"):
        status, v = kc.governing_version(self.versions(number, kind), date.fromisoformat(day),
                                         date.fromisoformat(observed) if observed else None)
        return status, (v.version_id.split("@")[1] if v else None)

    def test_elapsed_period_rule(self):
        self.assertEqual(kc.elapsed_day(date(2024, 1, 2), 6, "개월"), date(2024, 7, 3))
        self.assertEqual(kc.elapsed_day(date(2021, 3, 23), 2, "년"), date(2023, 3, 24))
        self.assertEqual(kc.elapsed_day(date(2024, 8, 30), 6, "개월"), date(2025, 3, 1))
        self.assertEqual(kc.elapsed_day(date(2024, 1, 2), 30, "일"), date(2024, 2, 2))
        self.assertEqual(kc.parse_date_expr("공포후 1년 6월이 경과한 날", date(2004, 1, 29)), date(2005, 7, 30))

    def test_frontmatter_and_self_check(self):
        fvs = [v for v in self.corpus.file_versions if v.kind == "법률"]
        self.assertEqual([v.self_check for v in fvs], ["match"] * 4)
        self.assertEqual(fvs[0].main_day, date(2020, 7, 3))
        self.assertEqual(fvs[0].ministries, ["행정안전부"])
        self.assertTrue(fvs[3].out_of_order)

    def test_article_timelines(self):
        v1, v2, v4 = self.versions("제2조")
        self.assertEqual((v1.effective_from, v2.effective_from), (date(2020, 7, 3), date(2021, 5, 4)))
        self.assertEqual((v4.effective_from, v4.basis), (date(2022, 1, 1), "exception_subarticle"))
        self.assertEqual(v1.effective_until, date(2021, 5, 4))
        self.assertEqual(self.versions("제3조")[0].effective_from, date(2021, 1, 1))
        self.assertEqual(self.versions("제4조")[0].effective_from, date(2021, 8, 5))
        # annotation-only differences do not create versions; 제4조 v3 is a real change
        self.assertEqual(len(self.versions("제4조")), 2)
        self.assertEqual(self.versions("제4조")[1].effective_from, date(2021, 9, 1))

    def test_ambiguous_flag(self):
        amb = self.versions("제1조")[1]
        self.assertTrue(amb.ambiguous_effective)
        self.assertEqual(amb.basis, "exception_date_unparsed")
        fv = next(v for v in self.corpus.file_versions if v.mst == "3")
        self.assertTrue(fv.ambiguous_effective)
        self.assertEqual(self.gold("제1조", "2021-05-31"), ("in_force", "1"))
        self.assertEqual(self.gold("제1조", "2021-06-02")[0], "ambiguous")
        self.assertEqual(self.gold("제1조", "2030-01-01")[0], "ambiguous")

    def test_version_at_date(self):
        self.assertEqual(self.gold("제3조", "2020-12-31"), ("not_yet", None))
        self.assertEqual(self.gold("제3조", "2021-01-01"), ("in_force", "1"))
        self.assertEqual(self.gold("제3조", "2021-07-01"), ("in_force", "4"))   # out-of-order v4 in force first
        self.assertEqual(self.gold("제4조", "2021-08-04"), ("not_yet", None))
        self.assertEqual(self.gold("제4조", "2021-08-05"), ("in_force", "2"))
        self.assertEqual(self.gold("제4조", "2021-09-01"), ("in_force", "3"))
        self.assertEqual(self.gold("제2조", "2021-12-31"), ("in_force", "2"))
        self.assertEqual(self.gold("제2조", "2022-01-01"), ("in_force", "4"))

    def test_as_known(self):
        # v4 (제2조③) promulgated 2021-07-01, effective 2022-01-01
        self.assertEqual(self.gold("제2조", "2022-02-01", "2021-06-15"), ("in_force", "2"))
        self.assertEqual(self.gold("제2조", "2022-02-01", "2021-07-02"), ("in_force", "4"))
        self.assertEqual(self.gold("제2조", "2021-12-01", "2021-07-02"), ("in_force", "2"))
        self.assertEqual(self.gold("제4조", "2021-08-10", "2021-05-31"), ("in_force", "2"))
        self.assertEqual(self.gold("제4조", "2021-09-10", "2021-05-31"), ("in_force", "2"))
        self.assertEqual(self.gold("제4조", "2021-09-10", "2021-06-01"), ("in_force", "3"))

    def test_parse_targets_and_foreign_blocks(self):
        t = kc.parse_targets("제164조의2, 제183조제2항ㆍ제3항 및 제210조부터 제212조까지의 개정규정은")
        self.assertEqual([(x.kind, x.article, x.hang) for x in t],
                         [("article", "제164조의2", None), ("unit", "제183조", 2), ("unit", "제183조", 3),
                          ("range", "제210조~제212조", None)])
        block = kc.Block("다른법", 9, date(2025, 1, 1),
                         "\n\n제1조(시행일) 이 법은 공포한 날부터 시행한다. 다만, 부칙 제2조제2항은 2025년 7월 1일부터 시행한다."
                         "\n\n제2조(다른 법률의 개정) ① 갑법 일부를 다음과 같이 개정한다.\n\n② 테스트법 일부를 다음과 같이 개정한다.\n")
        spec = kc.parse_effective(block, date(2025, 1, 1), "테스트법")
        self.assertFalse(spec.own_block)
        self.assertEqual(spec.amend_ref, ("2", 2))
        self.assertTrue(kc._relevant_buchik(spec.clauses[0].targets, spec.amend_ref))
        self.assertFalse(kc._relevant_buchik(spec.clauses[0].targets, ("2", 1)))

    def test_tasks(self):
        splits = {"테스트법": "test"}
        ctx = kt.Context(self.corpus, 7)
        for gen in (kt.generate_t1, kt.generate_t2):
            items = gen(ctx, splits)
            self.assertTrue(items)
            for item in items:
                obs = date.fromisoformat(item["observed"]) if item.get("observed") else None
                status, v = kc.governing_version(self.tl[item["article_key"]], date.fromisoformat(item["date"]), obs)
                self.assertNotEqual(status, "ambiguous")
                self.assertEqual(item["gold"], v.version_id if v else None)
        t1 = kt.generate_t1(ctx, splits)
        self.assertIn("not_yet", {i["gold_status"] for i in t1})
        self.assertFalse(any(i["article_key"] == "테스트법/법률:제1조" and i["date"] > "2021-06-01" for i in t1))
        t2 = kt.generate_t2(ctx, splits)
        self.assertTrue(any(i["differs_from_true"] for i in t2))
        self.assertIn(("테스트법/법률:제2조", "테스트법/시행령:제1조"), kt.law_decree_links(self.corpus))
        t3 = kt.generate_t3(ctx, splits, keep_both=1.0)
        self.assertTrue(t3)
        for item in t3:
            day = date.fromisoformat(item["date"])
            self.assertEqual(item["gold"], [kc.governing_version(self.tl[k], day)[1].version_id
                                            for k in item["article_keys"]])
        t4 = kt.generate_t4(ctx, splits, control_rate=0.0)
        sanction = [i for i in t4 if i["case_type"] == "sanction"]
        self.assertTrue(sanction)
        for item in t4:
            anchor = date.fromisoformat(item["events"][item["anchor_event"]])
            self.assertEqual(item["anchor_date"], anchor.isoformat())
            self.assertTrue(item["rule_basis"].startswith("행정기본법 제14조"))
            self.assertEqual(item["gold"][0], kc.governing_version(self.tl[item["article_keys"][0]], anchor)[1].version_id)
            self.assertTrue(item["anchor_matters"])
        docs, queries, qrels = kt.beir_view(self.corpus, t1 + t3, ctx)
        ids = {d["_id"] for d in docs}
        self.assertTrue(all(c in ids for c, _ in [(r[1], r[2]) for r in qrels["test"]]))
        self.assertTrue(json.dumps(queries[0], ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()

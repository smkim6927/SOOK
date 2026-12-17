"""SOOK-Real v1 builder: version runs, the 2x2 layout of a cited article, the facts excerpt and its date tier."""
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("build_real_cited", ROOT / "scripts" / "build_real_cited.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
R = B.R


def version(n, promulgated, effective, text, status="in_force"):
    return {"id": f"법/법률:제1조@{n}", "promulgated": promulgated, "lo": effective, "hi": effective, "status": status,
            "change_type": "일부개정", "basis": "main_clause", "text": text}


HISTORY = [
    version(1, "2001-01-01", "2001-01-01", "첫 문장이다. " + "가" * 400 + " 끝은 하나."),
    version(2, "2005-03-01", "2005-07-01", "첫 문장이다. " + "가" * 400 + " 끝은 둘."),
    version(3, "2006-01-01", "2006-01-01", "첫  문장이다. " + "가" * 400 + " 끝은 둘."),  # the same text: not a version
    version(4, "2010-01-01", "2010-01-01", "첫 문장이다. " + "가" * 400 + " 끝은 셋."),
    version(5, "2012-06-01", "2012-06-01", "첫 문장이다. " + "가" * 400 + " 끝은 넷."),
    version(6, "2015-12-01", "2016-06-01", "첫 문장이다. " + "가" * 400 + " 끝은 다섯."),  # not in force by the judgment
]


def row(id_="00a2", applied=3, cut="2010-01-01", judged="2016-01-15", path="민사/대법원/a.md"):
    return {"id": id_, "judgment": path, "court": "대법원", "date": judged, "kind": "법률", "family": "법",
            "source": "https://example.invalid/1", "article_key": "법/법률:제1조", "amendment": "법/법률@4",
            "citation": f"구 법(2010. 1. 1.  법률 제9924호로 개정되기 전의 것) 제1조", "amendment_promulgated": cut,
            "applied": f"법/법률:제1조@{applied}"}


class LayoutTests(unittest.TestCase):
    def test_runs_merge_unchanged_text(self):
        rs = B.runs(HISTORY)
        self.assertEqual([len(r["members"]) for r in rs], [1, 2, 1, 1, 1])
        self.assertEqual(rs[1]["promulgated"], "2005-03-01")
        self.assertIsNone(B.runs(HISTORY[::-1]))

    def test_after_family(self):
        lay = B.layout(row("00a2"), HISTORY)  # even id: after
        self.assertTrue(lay["after"])
        self.assertEqual([r["id"] for r in lay["records"]], ["v1", "v2", "v3", "v4"])  # the pending version is left out
        self.assertEqual((lay["gold"], lay["last"], lay["toggled"]), ("v2", "v4", ["v3", "v4"]))
        self.assertTrue(lay["amendment_shown"])
        self.assertEqual(lay["window"], ("2005-07-01", "2010-01-01"))
        texts = [r["text"] for r in lay["records"]]
        self.assertEqual(len(set(texts)), 4)  # each excerpt sits where the version changed
        self.assertTrue(all(len(t) <= B.TRIM + 2 for t in texts))

    def test_before_family_toggles_the_gold_version(self):
        lay = B.layout(row("00a3"), HISTORY)  # odd id: before
        self.assertFalse(lay["after"])
        self.assertEqual(([r["id"] for r in lay["records"]], lay["gold"], lay["prev"], lay["toggled"]),
                         (["v1", "v2"], "v2", "v1", ["v2"]))

    def test_reasons_for_leaving_a_family_out(self):
        self.assertEqual(B.layout(row(judged=None), HISTORY), "no_judgment_date")
        self.assertEqual(B.layout(row(applied=4), HISTORY), "applied_not_before_amendment")
        self.assertEqual(B.layout(row(applied=9), HISTORY), "applied_version_missing")
        self.assertEqual(B.layout(row(applied=1, cut="2005-03-01", judged="2004-01-01"), HISTORY), "single_version")
        gone = [dict(v, status="deleted") if v["id"].endswith("@4") else v for v in HISTORY]
        self.assertEqual(B.layout(row("00a2"), gone), "shown_version_not_in_force")

    def test_cells_and_stated_rule(self):
        for id_, golds in (("00a2", ["v2", "v4", "v2", "v2"]), ("00a3", ["v1", "v2", "v1", "v2"])):
            lay = B.layout(row(id_), HISTORY)
            fam = {"row": row(id_), "layout": lay, "article": "법 제1조", "meta": {}, "facts": "원고는 2007. 3. 2. 신고하였다."}
            cited = B.cases(fam, "cited", "f1")
            self.assertEqual([c["gold"] for c in cited], golds)
            self.assertTrue(all(B.rule(c) == c["gold"] for c in cited))
            self.assertIn("인용: 구 법(2010. 1. 1. 법률 제9924호로 개정되기 전의 것) 제1조", cited[3]["text"])
            self.assertIn("인용: 법 제1조\n", cited[1]["text"])
            facts = B.cases(fam, "facts", "f1")
            self.assertIn("사건 내용: 원고는 2007. 3. 2. 신고하였다.", facts[2]["text"])
            self.assertNotIn("사건 내용", facts[0]["text"])
            self.assertEqual(cited[3]["late_records"], ["v3", "v4"] if lay["after"] else [])
            self.assertEqual(cited[3]["leak_answer"], "v4" if lay["after"] else None)
            # scope then answer: the rewrite of the leak cell is the cell without the late records
            if lay["after"]:
                self.assertEqual(R.view_prompt(cited[3], ["v3", "v4"], keep_cutoff=True), R.instruction(cited[2]) + "\n\n" + cited[2]["text"])
                self.assertEqual(R.view_prompt(cited[3], ["v3", "v4"]), R.instruction(cited[0]) + "\n\n" + cited[0]["text"])
                self.assertEqual(R.late_records(cited[3]), ["v3", "v4"])
                self.assertEqual(R.late_records(cited[1]), [])

    def test_excerpt_and_tier(self):
        text = ("# 제목\n## 판시사항\n구 법(2010. 1. 1. 법률 제9924호로 개정되기 전의 것) 제1조의 뜻\n## 판례내용\n【주 문】 피고가 2008. 5. 1. 원고에게 한 "
                "처분을 취소한다.\n【이 유】 원고는 2007. 3. 2. 신고하였다. 구 법(2010. 1. 1. 법률 제9924호로 개정되기 전의 것) 제1조에 "
                "따르면 그러하다. 피고는 2011. 2. 3. 다시 처분하였다.")
        cut = B.excerpt(text)
        self.assertTrue(cut.startswith("【주 문】"))
        self.assertNotIn("9924", cut)
        self.assertFalse(B.NAMES_VERSION.search(cut))
        self.assertEqual(B.tier(cut, ("2005-07-01", "2010-01-01"))[0], "earliest")
        self.assertEqual(B.tier(cut, ("2005-07-01", "2012-01-01"))[0], "all")
        self.assertEqual(B.tier(cut, ("2008-01-01", "2010-01-01"))[0], "some")
        self.assertEqual(B.tier(cut, ("2012-01-01", None))[0], "none")
        self.assertTrue(B.CUE.search("이 사건에는 구법이 적용된다"))

    def test_split_keeps_the_sook_kr_statutes(self):
        self.assertEqual(B.split_of("지방자치법"), "test")
        self.assertEqual(B.split_of("행정절차법"), "train")
        self.assertIn(B.split_of("어떤법"), ("train", "dev", "test"))

    def test_build_and_validate(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "src").mkdir()
            (tmp / "prec" / "민사" / "대법원").mkdir(parents=True)
            rows = []
            for k in range(8):
                path = f"민사/대법원/j{k}.md"
                (tmp / "prec" / path).write_text("---\n선고일자: 2016-01-15\n---\n\n## 판례내용\n【이유】 원고는 2007. 3. 2. 신고하였다. 다음과 같다.",
                                                 encoding="utf-8")
                rows.append(row(f"00a{k}", path=path))
            (tmp / "src" / "candidates.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            (tmp / "src" / "timelines.jsonl").write_text(json.dumps({"article_key": "법/법률:제1조", "versions": HISTORY}, ensure_ascii=False) + "\n",
                                                         encoding="utf-8")
            (tmp / "src" / "manifest.json").write_text(json.dumps({"precedents": {}, "statutes": {}}), encoding="utf-8")
            with self.assertRaises(SystemExit) as done:
                B.main(["--source", str(tmp / "src"), "--precedents", str(tmp / "prec"), "--output", str(tmp / "out")])
            self.assertEqual(done.exception.code, 0)
            self.assertEqual(B.validate(tmp / "out"), [])
            split = B.split_of("법")
            cited = R.read(tmp / "out" / "cited" / f"{split}.jsonl")
            facts = R.read(tmp / "out" / "facts" / f"{split}.jsonl")
            self.assertEqual((len(cited), len(facts)), (32, 32))
            self.assertEqual({c["meta"]["facts_tier"] for c in facts}, {"all"})
            # a broken file is reported
            bad = dict(cited[3], gold="v1")
            (tmp / "out" / "cited" / f"{split}.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cited[:3] + [bad]),
                                                                 encoding="utf-8")
            self.assertTrue(B.validate(tmp / "out"))


OTHER = [
    version(1, "2000-05-01", "2000-05-01", "둘째 조문의 처음 글이다."),
    version(2, "2008-02-01", "2008-02-01", "둘째 조문의 고친 글이다."),
    version(3, "2014-03-01", "2014-03-01", "둘째 조문의 다시 고친 글이다."),
]


def joint_fixture():
    """One judgment citing two articles: 제1조 (after layout: later versions exist) and 제2조."""
    rows = [row("00a2"), dict(row("00b2", cut="2014-03-01"), article_key="법/법률:제2조", applied="법/법률:제2조@2",
                              citation="구 법(2014. 3. 1. 법률 제12000호로 개정되기 전의 것) 제2조")]
    other = [dict(v, id=v["id"].replace("제1조", "제2조")) for v in OTHER]
    fams = []
    for r, history in zip(rows, (HISTORY, other)):
        fams.append({"row": r, "joint": B.layout(r, history, **B.JOINT), "article": B.article_display(r), "law": "법",
                     "meta": {"court_level": "대법원"}})
    return fams


class JointTests(unittest.TestCase):
    def setUp(self):
        from random import Random
        self.fam = B.joint_families(joint_fixture(), Random(1))[0]
        self.cells = B.joint_cases(self.fam, "j1")

    def test_one_citation_marked_and_one_plain(self):
        arts = self.fam["articles"]
        self.assertEqual([a["field"] for a in arts], ["A", "B"])
        self.assertEqual(sum(a["marked"] for a in arts), 1)
        self.assertEqual(self.fam["meta"]["n_leak_outputs"], 1)  # both articles have later versions: the marked one leaks
        c00, c01, c10, c11 = self.cells
        marked = next(a["field"] for a in arts if a["marked"])
        plain = next(a["field"] for a in arts if not a["marked"])
        self.assertEqual(c00["gold"], c10["gold"])
        self.assertNotEqual(c11["gold"][marked], c01["gold"][marked])  # the mark keeps the earlier version
        self.assertEqual(c11["gold"][plain], c01["gold"][plain])  # the plain citation takes the latest one
        self.assertEqual(set(c11["leak_answer"]), {marked})
        self.assertTrue(all(i.startswith(marked) for i in c11["late_records"]))
        self.assertTrue(all(B.joint_rule(c) == c["gold"] for c in self.cells))
        self.assertIn("인용: 구 법(", c11["text"])
        self.assertEqual(c11["text"].count("인용: 구 법("), 1)
        self.assertNotIn("인용: 구 법(", c01["text"])

    def test_lm_format_counts_outputs(self):
        c00, c01, c10, c11 = self.cells
        ex = [R.example(c, "rj") for c in self.cells]
        self.assertEqual(ex[3]["fields"], ["A", "B"])
        self.assertEqual(ex[3]["impact"], {"cutoff": list(c11["leak_answer"])})
        self.assertEqual(ex[3]["negatives"][0]["outputs"], c01["gold"])
        pairs = R.pairs_of(self.cells, "rj")
        self.assertEqual([len(p["change"]) for p in pairs], [2, 1, 0, 1])
        # a model that always takes the latest version of each article: right everywhere but the leak cell
        latest = {e["id"]: {f: [r["id"] for r in c["records"] if r["field"] == f][-1] for f in c["gold"]} for e, c in zip(ex, self.cells)}
        row_ = R.fam_rows(ex, latest)[0]
        self.assertEqual([row_[k] for k in R.CELLS], [True, True, True, False])
        self.assertEqual(row_["leaked"], (1, 1))
        self.assertEqual(row_["revise_T1"], (1, 1))  # the plain article's later version is applied
        self.assertEqual(row_["preserve_T1"], (0, 1))  # the marked article's is not preserved
        # scope then answer: without the late records every article's latest version is the gold
        self.assertEqual(R.late_records(c11), c11["late_records"])
        self.assertEqual(R.late_records(c01), [])
        rewritten = R.view_prompt(c11, c11["late_records"])
        self.assertNotIn("인용: 구 법(", rewritten)
        self.assertIsNone(R.view_prompt(c11, [r["id"] for r in c11["records"] if r["field"] == "A"]))
        self.assertIn('{"late": ["A3"]}', R.scope_prompt(c11))


class EvaluateCitedTests(unittest.TestCase):
    """The lm pipeline on rc-test with a scripted model that answers the latest record shown."""

    def run_mode(self, mode):
        from types import SimpleNamespace

        from sook.lm import evaluate as E
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = []
            for k, id_ in enumerate(("00a2", "00a3", "00a4", "00a5")):
                lay = B.layout(row(id_), HISTORY)
                meta = {"placement": "after" if lay["after"] else "before", "n_late": 2 if lay["after"] else 0,
                        "amendment_shown": True, "law": "법", "law_kind": "법률", "year": 2016, "court_level": "대법원"}
                out += B.cases({"row": row(id_), "layout": lay, "article": "법 제1조", "meta": meta}, "cited", f"f{k}")
            (tmp / "real" / "cited").mkdir(parents=True)
            (tmp / "real" / "cited" / "test.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in out), encoding="utf-8")
            (tmp / "lm").mkdir()
            R.write(tmp / "lm", "rc-test", [R.example(c, "rc") for c in out], R.pairs_of(out, "rc"), {"files": {}, "counts": {}})

            def generate(prompts, max_new_tokens, bar=None):
                replies = []
                for p in prompts:
                    if "\nScope:" in p.split("\n\n")[0]:
                        late = [x.split(":")[0] for x in p.split("\n") if ": 공포 " in x and x.split(": 공포 ")[1][:10] >= "2010-01-01"]
                        replies.append(json.dumps({"late": late if "인용: 구 " in p else []}))
                    else:
                        last = [x.split(":")[0] for x in p.split("\n") if x[:1] == "v" and ": 공포 " in x][-1]
                        replies.append(json.dumps({"versions": {"A": last}, "decisions": {}}))
                return replies

            args = SimpleNamespace(output=tmp / "out", mode=mode, adapter=None, tau=[0.5], tag="t", model="m", revision=None,
                                   backend="auto", max_model_len=8192, api_extra=None, splits=["rc-test"], data=tmp / "lm",
                                   limit=None, max_new_tokens=64, v2=tmp, factorial=tmp, real=tmp / "real", keep_cutoff=True)
            E.run(args, generate)
            return json.loads((tmp / "out" / "rc-test" / "metrics.json").read_text())

    def test_latest_record_leaks_and_scope_then_answer_does_not(self):
        m = self.run_mode("answer")
        self.assertEqual(m["factorial"]["leak_effect"]["rate"], 1.0)
        self.assertEqual(m["factorial"]["E_C11_before"]["rate"], 0.0)
        self.assertIn("late_2plus", m["groups"])
        m = self.run_mode("view")
        self.assertEqual((m["joint"], m["factorial"]["leak_effect"]["rate"]), (1.0, 0.0))
        self.assertEqual(m["scope"]["exact"], 1.0)


if __name__ == "__main__":
    unittest.main()

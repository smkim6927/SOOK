"""Deterministic retrieval metrics and the BEIR-layout baseline runner (stub embedder, no GPU)."""
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

from evaluation import retrieval_eval
from evaluation.retrieval_metrics import aggregate, per_query


class MetricTests(unittest.TestCase):
    def test_hand_computed_values(self):
        qrels = {"q": {"a": 2, "c": 1}}
        rows = per_query(qrels, {"q": {"b": .9, "a": .8, "c": .1}}, ks=(1, 3))
        r = rows["q"]
        self.assertEqual((r["success@1"], r["recall@3"], r["mrr@3"]), (0., 1., .5))
        ideal = 2 + 1 / math.log2(3)
        self.assertAlmostEqual(r["ndcg@3"], (2 / math.log2(3) + 1 / math.log2(4)) / ideal)

    def test_ties_and_missing_queries(self):
        rows = per_query({"q": {"a": 1}, "r": {"x": 1}}, {"q": {"b": 1., "a": 1.}}, ks=(1,))
        self.assertEqual(rows["q"]["success@1"], 1.)  # tie broken by id: "a" before "b"
        self.assertEqual(rows["r"]["success@1"], 0.)  # absent from the run
        self.assertEqual(aggregate(rows)["success@1"], .5)


def stub_embed(texts, bar=None):
    """Bag of a few words, so 'subsidy' queries find subsidy articles regardless of version."""
    import torch
    words = ("subsidy", "contract", "tax")
    v = torch.tensor([[float(t.lower().count(w)) for w in words] + [.01] for t in texts])
    return torch.nn.functional.normalize(v, dim=-1)


class RunnerTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
    def test_date_filter_picks_the_version_in_force(self):
        docs = [
            {"_id": "art1@v1", "title": "art1", "text": "subsidy rate 50",
             "metadata": {"effective_from": "2020-01-01", "effective_until": "2023-01-01", "promulgated": "2019-12-01"}},
            {"_id": "art1@v2", "title": "art1", "text": "subsidy rate 70",
             "metadata": {"effective_from": "2023-01-01", "promulgated": "2022-06-01"}},
            {"_id": "art2@v1", "title": "art2", "text": "contract limit",
             "metadata": {"effective_from": "2020-01-01", "promulgated": "2019-12-01"}},
        ]
        queries = [{"_id": "q1", "text": "subsidy rate in 2021", "metadata": {"date": "2021-05-01", "family": "art1"}},
                   {"_id": "q2", "text": "subsidy rate in 2024", "metadata": {"date": "2024-05-01", "family": "art1"}}]
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            (data / "qrels").mkdir(parents=True)
            (data / "corpus.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
            (data / "queries.jsonl").write_text("".join(json.dumps(q) + "\n" for q in queries))
            (data / "qrels/test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\tart1@v1\t1\nq2\tart1@v2\t1\n")
            results = retrieval_eval.main(["--data", str(data), "--output", str(Path(tmp) / "out"), "--methods",
                                           "bm25", "bge-m3", "--date-filter"], embed=stub_embed)
            self.assertEqual(results["bge-m3"]["success@1"], .5)  # the two versions tie; id order decides
            self.assertEqual(results["bge-m3+date"]["success@1"], 1.)
            self.assertEqual(results["bm25+date"]["success@1"], 1.)
            self.assertEqual(results["bge-m3+date"]["families"], 1)
            run = json.loads((Path(tmp) / "out/bge-m3+date/run.json").read_text())
            self.assertNotIn("art1@v2", run["q1"])  # not yet in force on 2021-05-01

    def test_excluded_documents_are_never_ranked(self):
        docs = [{"_id": "a", "text": "subsidy"}, {"_id": "b", "text": "subsidy subsidy"}]
        query = {"_id": "q", "text": "subsidy", "metadata": {"excluded": ["b"]}}
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "qrels").mkdir()
            (data / "corpus.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
            (data / "queries.jsonl").write_text(json.dumps(query) + "\n")
            (data / "qrels/test.tsv").write_text("query-id\tcorpus-id\tscore\nq\ta\t1\n")
            retrieval_eval.main(["--data", str(data), "--output", str(data / "out"), "--methods", "bm25"])
            self.assertEqual(list(json.loads((data / "out/bm25/run.json").read_text())["q"]), ["a"])


if __name__ == "__main__":
    unittest.main()


class FiscalQATests(unittest.TestCase):
    def test_build_maps_versions_dates_and_families(self):
        from datetime import datetime
        import pyarrow as pa
        import pyarrow.parquet as pq
        from benchmarks.adapters import fiscalqa
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            pq.write_table(pa.table({
                "id": ["v1", "v2"], "cid": ["a", "a"], "num": ["156", "156"], "etat": ["MODIFIE", "VIGUEUR"],
                "texte_clean": ["old", "new"], "date_debut": [datetime(2000, 1, 1), datetime(2006, 1, 1)],
                "date_fin": [datetime(2006, 1, 1), datetime(2999, 1, 1)], "code_id": ["LEGITEXT000006069577"] * 2}),
                src / "articles_cgi_versioned.parquet")
            (src / "questions.json").write_text(json.dumps([
                {"qid": "_CANARY_", "regime": "_CANARY_"},
                {"qid": "R3-x", "regime": "R3", "prompt": "Au 3 août 2005 ?", "date_anchor": "2005-08-03",
                 "gold": {"article_cid": "a", "version_id": "v1"}}]))
            (src / "scored209_qids.txt").write_text("R3-x\n")
            manifest = fiscalqa.build(src, src / "out")
            docs = [json.loads(line) for line in (src / "out/corpus.jsonl").read_text().splitlines()]
            query = json.loads((src / "out/queries.jsonl").read_text())
        self.assertEqual((manifest["documents"], manifest["queries"]), (2, 1))
        self.assertEqual(docs[1]["metadata"]["effective_until"], None)  # 2999-01-01 means still in force
        self.assertEqual((docs[0]["title"], query["metadata"]), ("CGI article 156", {"date": "2005-08-03", "family": "a", "cid": "a"}))

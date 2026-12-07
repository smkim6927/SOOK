"""Public-benchmark QA harness with a stub model: loaders, memory views, answer/score/summary."""
import contextlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

from baselines import memory_qa as mq
from benchmarks import qa
from evaluation import bench_qa


class Stub:
    """Extraction: one fact per item ('<subject> <attribute> is <value>.'); answers: the value of
    the last memory line naming the asked attribute; judge: yes if the reference is in the answer."""
    commit = backend = None
    truncated = 0

    @staticmethod
    def count(text):
        return len(text) // 4

    def __call__(self, prompts, max_new_tokens, bar=None):
        if bar is not None:
            bar.update(len(prompts))
        out = []
        for p in prompts:
            if p.startswith("List the facts"):
                facts = [json.dumps({"item": int(n), "subject": s, "attribute": a, "value": v})
                         for n, s, a, v in re.findall(r"\[item (\d+)[^\]]*\] (\w+) (\w+) is (\w+)\.", p)]
                out.append("\n".join(facts))
            elif p.startswith("Decide whether"):
                ref = re.search(r"Reference answer: (.*)", p)[1].lower()
                out.append("yes" if ref in re.search(r"Response: (.*)", p)[1].lower() else "no")
            else:
                attribute = re.search(r"Question: what is the (\w+)", p)
                values = re.findall(rf"{attribute[1]}: (\w+)", p) if attribute else []
                out.append(values[-1] if values else "I do not know")
        return out


def embed(texts, bar=None):
    """Stub dense embedder: word counts over a tiny vocabulary, unit length."""
    import torch
    words = ("residence", "darwin", "melbourne", "chat")
    vectors = torch.tensor([[float(t.lower().count(w)) for w in words] + [.1] for t in texts])
    return torch.nn.functional.normalize(vectors, dim=-1)


def case(texts, questions):
    items = tuple(qa.Item(i, f"2024-01-{i + 1:02d}", t) for i, t in enumerate(texts))
    return qa.Case("memconflict", "c1", items, tuple(questions))


class MemoryViewTests(unittest.TestCase):
    def test_stores_differ_only_in_what_they_keep(self):
        facts = [{"item": 0, "date": "2024-01-01", "subject": "user", "attribute": "residence", "value": "Darwin",
                  "valid_from": None, "valid_until": None, "condition": None},
                 {"item": 2, "date": "2024-01-03", "subject": "User", "attribute": "Residence", "value": "Melbourne",
                  "valid_from": "2024-01-03", "valid_until": None, "condition": None}]
        c = case(["a", "b", "c"], [])
        late = qa.Question("q", "k", "where did the user live?", ("x",), 3, "2024-01-04")
        early = qa.Question("q", "k", "where does the user live?", ("x",), 1)
        view = lambda f, q, m: mq.memory_view(f, c, q, m, Stub.count, 1000)  # noqa: E731
        self.assertNotIn("Darwin", view(facts, late, "mem_latest"))
        self.assertIn("Melbourne", view(facts, late, "mem_latest"))
        both = view(facts, late, "mem_bitemporal")
        self.assertIn("Darwin", both)
        self.assertIn("replaced by #1 (arrived 2024-01-03)", both)
        self.assertIn("holds 2024-01-03 to open", both)
        self.assertNotIn("[arrived", view(facts, late, "mem_append"))
        self.assertNotIn("Melbourne", view(facts, early, "mem_bitemporal"))  # not yet known
        self.assertIn("asked on 2024-01-04", both)


class RetrievalTests(unittest.TestCase):
    def test_given_scores_choose_the_chunks(self):
        c = case(["user residence is Darwin.", "chat", "user residence is Melbourne."], [])
        q = qa.Question("q", "k", "where?", ("x",), 3)
        memory = mq.rag(c, q, Stub.count, 20, scores=[0.1, 0.0, 0.9])  # room for one chunk
        self.assertIn("Melbourne", memory)
        self.assertNotIn("Darwin", memory)
        with self.assertRaises(ValueError):
            mq.rag(c, q, Stub.count, 20, scores=[0.1, 0.9])


class LoaderTests(unittest.TestCase):
    def test_hub_hosted_schemas(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            lme = tmp / "longmemeval_s_cleaned.json"
            lme.write_text(json.dumps([{"question_id": "q1_abs", "question_type": "knowledge-update",
                                        "question": "Where?", "answer": 3, "question_date": "2023/06/01 (Thu) 10:00",
                                        "haystack_dates": ["2023/05/02 (Tue) 09:00", "2023/05/01 (Mon) 23:00"],
                                        "haystack_session_ids": ["s2", "s1"],
                                        "haystack_sessions": [[{"role": "user", "content": "later"}],
                                                              [{"role": "user", "content": "earlier"}]]}]))
            (c,) = qa.longmemeval(lme)
            self.assertEqual([i.text for i in c.items], ["user: earlier", "user: later"])
            self.assertEqual((c.questions[0].kind, c.questions[0].answers), ("knowledge-update/abstention", ("3",)))
            mab = tmp / "Conflict_Resolution-00000-of-00001.parquet"
            import pyarrow as pa
            import pyarrow.parquet as pq
            pq.write_table(pa.Table.from_pylist([{
                "context": "Here is a list of facts:\n0. A lives in X.\n1. A lives in Y.\n", "questions": ["Where?"],
                "answers": [["Y", ""]], "metadata": {"source": "factconsolidation_sh_6k", "qa_pair_ids": ["k0"]}}]), mab)
            (c,) = qa.memoryagentbench(mab)
            self.assertEqual(([i.index for i in c.items], c.questions[0].answers), ([0, 1], ("Y",)))
            mint = tmp / "state_tracking-00000-of-00001.parquet"
            pq.write_table(pa.Table.from_pylist([{
                "id": "000", "contexts": [{"content": "Mary went home.", "timestamp": ""}],
                "questions": [{"question": "Where is Mary?", "answer": "home", "question_type": "simple",
                               "metadata": "{}"}], "metadata": ""}]), mint)
            (c,) = qa.minteval(mint)
            self.assertEqual((c.items[0].date, c.questions[0].kind), (None, "state_tracking:simple"))

    def test_sampling_keeps_rare_kinds(self):
        qs = [qa.Question(f"q{i}", "common", "?", ("a",), 1) for i in range(20)] + [qa.Question("r", "rare", "?", ("a",), 1)]
        (c,) = qa.sample([qa.Case("d", "c", (qa.Item(0, None, "x" * 50),), tuple(qs))], per_case=4, max_item_chars=10)
        self.assertIn("rare", {q.kind for q in c.questions})
        self.assertEqual(len(c.items[0].text), 10)


class HarnessTests(unittest.TestCase):
    def test_answer_judge_summary(self):
        c = case(["user residence is Darwin.", "chat", "user residence is Melbourne."],
                 [qa.Question("q1", "dynamic_conflict", "what is the residence now?", ("Melbourne",), 3, "2024-01-03"),
                  qa.Question("q2", "dynamic_conflict", "what is the residence?", ("Darwin",), 1, "2024-01-01")])
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(bench_qa, "select_cases", lambda d, a: [c]):
            run = Path(tmp)
            bench_qa.retrieve(bench_qa.parse(["retrieve", "--dataset", "memconflict", "--output", str(run)]),
                              embed, Stub.count)
            dense = json.loads((run / "memconflict/dense_retrieval.json").read_text())["scores"]
            self.assertEqual([len(dense[f"c1\t{q}"]) for q in ("q1", "q2")], [3, 1])  # visible chunks only
            bench_qa.answer(bench_qa.parse(["answer", "--dataset", "memconflict", "--output", str(run)]), Stub())
            config = json.loads((run / "memconflict/config.json").read_text())
            (run / "memconflict/rag_dense/predictions.jsonl").unlink()
            bench_qa.answer(bench_qa.parse(["answer", "--dataset", "memconflict", "--output", str(run)]), Stub())
            rerun = json.loads((run / "memconflict/config.json").read_text())
            self.assertEqual((rerun["facts"], rerun["dense"]["chunks"]), (config["facts"], 3))  # kept across reruns
            bench_qa.score(bench_qa.parse(["score", "--runs", str(run)]))
            bench_qa.judge(bench_qa.parse(["judge", "--runs", str(run), "--model", "stub/judge"]), Stub())
            rows = {m: [json.loads(line) for line in
                        (run / "memconflict" / m / "predictions.jsonl").read_text().splitlines()] for m in mq.METHODS}
            self.assertEqual([r["match"] for r in rows["mem_latest"]], [True, True])
            self.assertTrue(all("judge" not in r for r in rows["mem_latest"]))  # verdicts live beside, not inside
            verdicts = (run / "memconflict/mem_latest/judge-stub-judge.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(v)["judge"] for v in verdicts], [True, True])
            self.assertTrue(all(r["family"] == "c1" for r in rows["full"]))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                bench_qa.summary(bench_qa.parse(["summary", "--runs", str(run)]))
            self.assertIn("| mem_bitemporal |", out.getvalue())
            self.assertIn("vs mem_latest", out.getvalue())
            self.assertIn("Auxiliary only", out.getvalue())
            metrics = json.loads((run / "memconflict/full/metrics.json").read_text())
            self.assertEqual((metrics["questions"], metrics["scorer"]), (2, "deterministic"))

    def test_reruns_follow_ids_and_settings(self):
        c = case(["user residence is Darwin.", "user residence is Melbourne."],
                 [qa.Question("q1", "k", "what is the residence?", ("Melbourne",), 2)])
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(bench_qa, "select_cases", lambda d, a: [c]):
            run = Path(tmp)
            args = ["answer", "--dataset", "memconflict", "--output", str(run), "--methods", "full", "rag"]
            bench_qa.answer(bench_qa.parse(args), Stub())
            stamp = (run / "memconflict/rag/predictions.jsonl").stat().st_mtime_ns
            bench_qa.answer(bench_qa.parse(args), Stub())  # nothing changed: nothing recomputed
            self.assertEqual((run / "memconflict/rag/predictions.jsonl").stat().st_mtime_ns, stamp)
            bench_qa.answer(bench_qa.parse(args + ["--rag-tokens", "50"]), Stub())  # a setting changed
            self.assertEqual(json.loads((run / "memconflict/rag/settings.json").read_text())["budget"], 50)
            self.assertEqual(json.loads((run / "memconflict/full/settings.json").read_text())["budget"], 28000)

    def test_legacy_judge_rows_move_out_of_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            d = run / "atoke/full"
            d.mkdir(parents=True)
            row = {"dataset": "atoke", "method": "full", "family": "c", "query": "q", "kind": "k", "question": "?",
                   "gold": ["Paris"], "prediction": "It is Paris.", "match": True, "judge": False,
                   "evidence_correct": False}
            (d / "predictions.jsonl").write_text(json.dumps(row) + "\n")
            (d / "metrics.json").write_text(json.dumps({"judge_model": "Qwen/Qwen3-8B"}))
            bench_qa.score(bench_qa.parse(["score", "--runs", str(run)]))
            new = json.loads((d / "predictions.jsonl").read_text())
            self.assertNotIn("judge", new)
            self.assertNotIn("evidence_correct", new)
            self.assertEqual((new["match"], new["exact"], round(new["f1"], 3)), (True, False, 0.5))  # 3 tokens vs 1
            self.assertFalse(json.loads((d / "judge-Qwen-Qwen3-8B.jsonl").read_text())["judge"])


class ExtractionTests(unittest.TestCase):
    def test_units_stop_at_visibility_boundaries(self):
        c = case(["a x is 1.", "a y is 2.", "a z is 3."],
                 [qa.Question("q1", "k", "?", ("1",), 1), qa.Question("q2", "k", "?", ("3",), 3)])
        seen = []

        class Recorder(Stub):
            def __call__(self, prompts, max_new_tokens, bar=None):
                seen.extend(prompts)
                return super().__call__(prompts, max_new_tokens, bar)

        args = bench_qa.parse(["answer", "--dataset", "memconflict", "--output", "x", "--unit-tokens", "3000"])
        with tempfile.TemporaryDirectory() as tmp:
            facts = bench_qa.extract([c], Recorder(), args, Path(tmp) / "cache.jsonl")
        self.assertEqual(len(seen), 2)  # items 0 | items 1-2, though all three fit in one unit
        self.assertNotIn("[item 1", seen[0])
        self.assertEqual(sorted(f["item"] for f in facts["c1"]), [0, 1, 2])


class ScoreTests(unittest.TestCase):
    def test_deterministic_scores(self):
        self.assertEqual(bench_qa.deterministic("The answer is Paris", ["paris"]),
                         {"match": True, "exact": False, "f1": 0.5})
        self.assertTrue(bench_qa.exact("Paris.", ["paris"]))
        self.assertEqual(bench_qa.token_f1("", ["paris"]), 0.)


if __name__ == "__main__":
    unittest.main()

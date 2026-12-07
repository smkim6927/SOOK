import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.qa import Case, Item, Question
from evaluation.overnight import ablation as ab, common as io, scoring, stats


class TinyModel:
    truncated = 0
    count = staticmethod(lambda s: len(s.split()))

    def __init__(self):
        self.tokenizer = self
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        return "<user> " + messages[0]["content"] + " <answer>"

    def __call__(self, prompts, tokens):
        self.calls.extend(prompts)
        return [
            "Paris"
            if not p.startswith("List the facts")
            else '{"item":0,"subject":"Ada","attribute":"city","value":"Paris","valid_from":"2020","condition":"winter"}'
            for p in prompts
        ]


def question(qid, visible):
    return Question(qid, "dynamic_conflict", "Where does Ada live?", ("PRIVATE GOLD",), visible)


def args(tmp):
    return argparse.Namespace(
        archive=tmp / "archive",
        output=tmp / "output",
        dataset="memconflict",
        backend="vllm",
        batch_size=2,
        extra_arms=False,
        device="cpu",
        comparisons=None,
    )


class OvernightTests(unittest.TestCase):
    def test_rescore_contract(self):
        row = {
            "family": "c",
            "query": "q",
            "dataset": "memconflict",
            "kind": "static_conflict",
            "question": "Where?",
            "gold": ["Records conflict. The correct city is Paris."],
            "prediction": "You do not know.",
        }
        a, b = scoring.score_batch(
            [row, {**row, "prediction": "The correct city is Paris despite one different record."}],
            lambda triples: [0.9 for _ in triples],
        )
        self.assertFalse(a["answer_correct"])
        self.assertTrue(b["answer_correct"])
        self.assertIsNone(b["evidence_correct"])
        self.assertFalse(scoring.abstains("I don't know the year, but she lives in Paris."))
        self.assertTrue(scoring.deterministic({**row, "dataset": "longmemeval", "kind": "x/abstention"})[0])
        self.assertFalse(
            scoring.deterministic(
                {**row, "gold": ["2"], "prediction": "12.", "dataset": "minteval", "kind": "x:counting"}
            )[0]
        )
        self.assertFalse(
            scoring.deterministic({**row, "gold": ["York"], "prediction": "New York", "dataset": "atoke"})[0]
        )
        self.assertTrue(
            scoring.deterministic(
                {**row, "gold": ["York", "Eboracum"], "prediction": "Eboracum.", "dataset": "atoke"}
            )[0]
        )

    def test_conflicting_reference_and_negated_change(self):
        row = {
            "family": "c",
            "query": "q",
            "dataset": "memconflict",
            "kind": "static_conflict",
            "question": "When was Ada born?",
            "gold": ["Records disagree. The correct date is April 2, 1980; another source lists 1983-01-01."],
            "prediction": "Ada was born on 1983-01-01.",
        }
        self.assertEqual(scoring.deterministic(row), (False, "designated_date"))
        self.assertTrue(scoring.deterministic({**row, "prediction": "Ada was born on 1980-04-02."})[0])
        self.assertFalse(
            scoring.deterministic(
                {
                    **row,
                    "question": "Did her status change?",
                    "kind": "dynamic_conflict",
                    "gold": ["Yes."],
                    "prediction": "Her status did not change.",
                }
            )[0]
        )
        self.assertEqual(scoring.references({**row, "question": "Which sources disagree?"}), row["gold"])

    def test_ablation_extraction_and_resume(self):
        case = Case(
            "memconflict",
            "c",
            (Item(0, "2020", "Paris"), Item(1, "2021", "FUTURE_VALUE")),
            (question("q1", 1), question("q2", 2)),
        )
        qs = {
            (case.case_id, q.qid): {
                "family": "c",
                "query": q.qid,
                "question": q.text,
                "gold": list(q.answers),
                "kind": q.kind,
            }
            for q in case.questions
        }
        model = TinyModel()
        with tempfile.TemporaryDirectory() as tmp:
            a = args(Path(tmp))
            with (
                patch.object(
                    io,
                    "archive_cases",
                    return_value=(
                        [case],
                        qs,
                        {},
                        {"budgets": {"unit_tokens": 3000, "answer_tokens": 96, "extract_tokens": 1024}},
                    ),
                ),
                patch.object(io, "archived_rows"),
            ):
                ab.run(a, model)
                journal = a.output / "p1/memconflict/append.jsonl"
                early, late = io.lines(journal)
                self.assertEqual(len(early["evidence_ids"]), 1)
                self.assertNotIn("FUTURE_VALUE", model.calls[0])
                self.assertNotIn("PRIVATE GOLD", "\n".join(model.calls))
                count = len(model.calls)
                ab.run(a, model)
                self.assertEqual(len(model.calls), count)
                io.atomic(journal, json.dumps(early) + "\n" + '{"incomplete"')
                ab.run(a, model)
                self.assertEqual(len(model.calls), count + 1)
                self.assertEqual(late, io.lines(journal)[1])
                self.assertEqual(set(ab.evaluate(a, lambda xs: [0.1] * len(xs))), set(ab.ARMS))

    def test_context_fields_ranking_and_budget(self):
        c = Case("atoke", "c", (Item(0, None, "Paris"), Item(1, None, "London")), ())
        facts = [
            dict(
                subject="Ada",
                attribute="city",
                value=x.text,
                item=x.index,
                source_text="record " + x.text,
                date=None,
                id=str(x.index),
                source_id="s" + str(x.index),
                valid_from="2020",
                valid_until=None,
                condition="in winter",
            )
            for x in c.items
        ]
        q = question("late", 2)
        ranking = ab.rank(facts, c, q)
        views = {m: ab.view(m, q, ranking, TinyModel()) for m in ab.ARMS}
        self.assertNotIn("holds", views["append"][0])
        self.assertNotIn(" | arrived", views["valid"][0])
        self.assertIn(" | arrived", views["arrival_valid"][0])
        self.assertIn("replaced by #1", views["bitemporal"][0])
        self.assertIn("condition: in winter", views["bitemporal"][0])
        self.assertIn("Source: record Paris", views["source"][0])
        _, limited = ab.view("source", q, ranking, TinyModel(), views["source"][1]["prompt_tokens"] - 1)
        self.assertTrue(limited["budget_truncated"])
        self.assertTrue(limited["source_ids_dropped"])
        self.assertTrue(all(v[1]["ranked_fact_ids"] == limited["ranked_fact_ids"] for v in views.values()))
        self.assertEqual(
            ab.sourced_facts('{"item":5,"subject":"A","attribute":"B","value":"z"}', [(c.items[0], "x")], "u"), []
        )

    def test_paired_metrics_and_multiple_tests(self):
        def row(role, hit):
            return dict(
                family="chain",
                query="chain/0/" + role,
                kind="AToKe-ME:" + role,
                answerable=True,
                explicit_abstention=False,
                answer_correct=hit,
            )

        rows = [row("historical", True), row("updated", False)]
        self.assertEqual(stats.metrics(rows)["paired_temporal"]["rate"], 0.0)
        with self.assertRaises(ValueError):
            stats.metrics(rows[:1])
        self.assertEqual(stats.holm({"a": 0.01, "b": 0.011, "c": 1.0}), {"a": 0.03, "b": 0.03, "c": 1.0})
        self.assertEqual(stats.compare(io.indexed(rows), io.indexed(rows))["sign_flip_p"], 1.0)
        with self.assertRaises(ValueError):
            stats.compare(io.indexed(rows), io.indexed(rows[:1]))

    def test_source_and_output_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            io.manifest(root, {"k": ("a", "b")})
            io.manifest(root, {"k": ("a", "b")})
            with self.assertRaises(ValueError):
                io.manifest(root, {"k": ["b"]})
            with self.assertRaises(ValueError):
                io.separate(root, root / "old")
            with self.assertRaises(ValueError):
                io.indexed([{"query": 1, "family": "x"}] * 2)

"""Regression checks for time leakage, family isolation, evidence scoring and adapters."""
from dataclasses import replace
from datetime import date
from pathlib import Path
import tempfile
import unittest

from baselines.selectors import temporal_resolver
from benchmarks.adapters.memconflict import questions as memconflict_questions
from benchmarks.adapters.timeconflict import UnscorableRange, adapt, anchors, interval
from benchmarks.schema import Episode
from benchmarks.timelinegen.generator import generate, make_world
from benchmarks.timelinegen.validator import validate_episode, validate_split
from evaluation.metrics import summarize
from evaluation.runner import run_episode
from sook.memory import MemoryBank
from sook.models import TemporalGate
from sook.training import train


class TimelineTests(unittest.TestCase):
    def setUp(self):
        self.early = make_world(1, "test", 911, True)
        self.late = make_world(1, "test", 911, False)

    def test_as_known_change_and_control(self):
        for world, changes in [(self.early, True), (self.late, False)]:
            rows = list(run_episode(world, "temporal_resolver"))
            self.assertNotEqual(rows[0]["known_at"], rows[1]["known_at"])
            self.assertEqual(rows[0]["valid_at"], rows[1]["valid_at"])
            self.assertEqual(rows[0]["selected"] != rows[1]["selected"], changes)
            self.assertTrue(all(r["evidence_correct"] for r in rows))

    def test_private_future_notice_is_unavailable(self):
        q = self.early.probes[0].query
        bank = MemoryBank()
        for record in reversed(self.early.records):
            bank.observe(record)
        visible = bank.snapshot(q.known_at)
        self.assertFalse(any(r.supersedes is not None for r in visible))
        self.assertEqual(temporal_resolver(visible, q), self.early.probes[0].gold_id)

    def test_stale_evidence_can_have_correct_answer(self):
        scores = summarize(list(run_episode(self.early, "versioned_rag")))
        self.assertEqual(scores["answer_accuracy"]["hits"], 9)
        self.assertLess(scores["evidence_accuracy"]["hits"], 9)
        self.assertGreater(scores["suppression_leakage"]["hits"], 0)

    def test_switch_group_uses_one_bank_and_penalizes_deletion(self):
        persistent = summarize(list(run_episode(self.early, "temporal_resolver")))
        destructive = summarize(list(run_episode(self.early, "hard_forgetting")))
        self.assertEqual(persistent["stateful_switching_accuracy"]["hits"], 1)
        self.assertEqual(destructive["reactivation_accuracy"]["hits"], 0)
        self.assertLess(destructive["mean_stored_records"], persistent["mean_stored_records"])
        # Same rule as the resolver: its errors come from deleted records, never from stale picks,
        # so it cannot coincide with append-only.
        self.assertEqual(destructive["suppression_leakage"]["hits"], 0)
        appended = [r["selected"] for r in run_episode(self.early, "append_only")]
        self.assertNotEqual(appended, [r["selected"] for r in run_episode(self.early, "hard_forgetting")])

    def test_half_open_condition_and_abstention(self):
        rows = list(run_episode(self.early, "temporal_resolver"))
        scoped = self.early.probes[5]
        boundary = self.early.probes[6]
        self.assertNotEqual(rows[5]["selected"], rows[6]["selected"])
        scoped_record = next(r for r in self.early.records if r.memory_id == scoped.gold_id)
        self.assertEqual(scoped_record.valid_until, boundary.query.valid_at)
        self.assertIsNone(rows[7]["selected"])

    def test_gold_never_reaches_nonoracle(self):
        altered = replace(self.early, probes=tuple(replace(p, gold_id=None) for p in self.early.probes))
        before = [r["selected"] for r in run_episode(self.early, "temporal_resolver")]
        after = [r["selected"] for r in run_episode(altered, "temporal_resolver")]
        self.assertEqual(before, after)

    def test_split_is_deterministic_and_rejects_family_leakage(self):
        episodes = list(generate(10, 911))
        validate_split(episodes)
        self.assertEqual(episodes, list(generate(10, 911)))
        self.assertEqual(Episode.from_json(episodes[0].to_json()), episodes[0])
        with self.assertRaisesRegex(ValueError, "family split leakage"):
            validate_split([self.early, replace(self.late, split="train")])

    def test_bitemporal_pair_requires_same_valid_time(self):
        p = self.early.probes[1]
        changed = replace(p, query=replace(p.query, valid_at=self.early.probes[2].query.valid_at))
        altered = replace(self.early, probes=(self.early.probes[0], changed, *self.early.probes[2:]))
        with self.assertRaisesRegex(ValueError, "fixed valid time"):
            validate_episode(altered)

    def test_fit_rejects_external_and_test_data_and_roundtrips(self):
        for ep in [self.early, replace(self.early, split="train", source="external")]:
            with self.assertRaisesRegex(ValueError, "only the TimelineGen training"):
                train([ep])
        model = train([replace(self.early, split="train")], epochs=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gate.json"
            model.save(path)
            self.assertEqual(model, TemporalGate.load(path))
        self.assertTrue(any(w != 0. for w in model.weights))


class AdapterTests(unittest.TestCase):
    def test_dates_points_and_abutting_intervals(self):
        one = interval("2020-01-01")
        self.assertEqual(one[1], date(2020, 1, 2))
        old = interval("2020-01-01 to 2020-02-01")
        new = interval("2020-02-01 to ...")
        a, b = anchors(old, new)
        self.assertLess(a, new[0])
        self.assertGreaterEqual(b, old[1])
        with self.assertRaisesRegex(UnscorableRange, "inverted"):
            interval("2024-03-04 to 2023-03-04")
        with self.assertRaisesRegex(UnscorableRange, "no_exclusive_updated_anchor"):
            anchors(old, interval("2020-02-01"))

    def test_external_missing_publication_is_valid_time_only(self):
        row = {"case_id": 2, "requested_rewrite": {"subject": "S"}, "answer": "A", "new_answer": "B",
               "_raw": {"relation_label": "place", "before_time_range": "2001-01-01",
                        "after_time_range": "2002-01-01 to ..."},
               "qa_evaluation": {"before": {"question": ["Where in 2001?"], "answer": "A"},
                                 "after": {"question": ["Where since 2002?"], "answer": "B"}}}
        episode = adapt(row, "factual")
        validate_episode(episode)
        scores = summarize(list(run_episode(episode, "temporal_resolver")))
        self.assertEqual(scores["temporal_conflict_paired_accuracy"]["hits"], 1)
        self.assertIsNone(scores["bitemporal_paired_accuracy"]["rate"])

    def test_native_session_cutoff(self):
        row = {"ID": "p", "Full_Session_Chain": [
            {"Session_ID": i, "Session_Questions": [
                {"question_id": "q", "conflict_type": "dynamic", "question": "Which?",
                 "answer": f"value {i}"}]} for i in (1, 2)]}
        qs = list(memconflict_questions(row))
        self.assertEqual([q.context_count for q in qs], [1, 2])


if __name__ == "__main__":
    unittest.main()

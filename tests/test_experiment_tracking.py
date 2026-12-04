from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from benchmarks.timelinegen.generator import make_world
from evaluation.longmemeval_retrieval import run as retrieve
from evaluation.metrics import summarize
from evaluation.runner import evaluate_methods, run_episode
from sook.paired_sft import choice_prompt, training_pairs
from sook.tracking import tracking
from sook.training import train


class TrackingTests(unittest.TestCase):
    def test_cumulative_metrics_match_traces_including_final_partial_interval(self):
        # One ungrouped query exercises different query and pair denominators per episode.
        episodes = [make_world(i, "dev", 911, i % 2 == 0) for i in range(4)]
        episodes[1] = replace(episodes[1], probes=(episodes[1].probes[-1],))
        tracker = Mock()
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"SOOK_LOG_EVERY": "3"}):
            output = Path(tmp)
            report = evaluate_methods(episodes, ["versioned_rag"], {}, output, tracker)
            rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual(summarize(rows), report["methods"]["versioned_rag"])
            self.assertEqual(json.loads((output / "metrics.json").read_text()), report)
        points = [call.args[0] for call in tracker.log.call_args_list]
        self.assertEqual([p["versioned_rag/episodes"] for p in points], [1, 3, 4])
        for point, end in zip(points, [1, 3, 4], strict=True):
            reference = summarize([row for ep in episodes[:end] for row in run_episode(ep, "versioned_rag")])
            for key, metric in reference.items():
                name = f"versioned_rag/{key}"
                if isinstance(metric, dict):
                    self.assertEqual(point[name + "_n"], metric["n"])
                    self.assertEqual(point[name + "_hits"], metric["hits"])
                    self.assertEqual(point.get(name), metric["rate"])
                else:
                    self.assertEqual(point[name], metric)

    def test_retrieval_progress_counts_skips_but_recall_uses_scored_questions(self):
        def question(key, answer):
            return {"question_id": key, "question_type": "test", "question": "where",
                    "haystack_sessions": [[{"role": "user", "content": "here", "has_answer": answer}]]}

        rows = [question("1_abs", True), question("2", True), question("3", False)]
        tracker = Mock()
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"SOOK_LOG_EVERY": "7"}), \
                patch("evaluation.longmemeval_retrieval.rank_sessions", return_value=[0]):
            result = retrieve(iter(rows), Path(tmp), total=len(rows), tracker=tracker)
        self.assertEqual(result["source_rows"], 3)
        self.assertEqual(result["evaluated"], 1)
        self.assertIs(type(result["metrics"]["recall_all@5"]["hits"]), int)
        last = tracker.log.call_args.args[0]
        self.assertEqual(last["bm25/source_rows"], 3)
        self.assertEqual(last["bm25/recall_any@1_n"], 1)
        self.assertEqual(last["bm25/recall_all@5"], 1.)

    def test_gate_logging_preserves_weights_and_reports_actual_epochs(self):
        episode = make_world(12, "train", 911, True)
        callback = Mock()
        baseline = train([episode], epochs=3)
        self.assertEqual(baseline, train([episode], epochs=3, on_epoch=callback))
        self.assertEqual([c.args[0] for c in callback.call_args_list], [1, 2, 3])
        for _, loss, lr, n in (c.args for c in callback.call_args_list):
            self.assertGreater(loss, 0.)
            self.assertGreater(lr, 0.)
            self.assertGreater(n, len(episode.probes))

    def test_explicitly_disabled_tracking_needs_no_sdk_or_authentication(self):
        with patch.dict("os.environ", {"WANDB_MODE": "disabled", "WANDB_PROJECT": "testing"}), \
                patch.dict("sys.modules", {"wandb": None}), tracking("disabled", ".", {}) as run:
            self.assertIsNone(run)


class PairedDataTests(unittest.TestCase):
    def test_pair_targets_and_visible_options(self):
        for crosses in (False, True):
            ep = make_world(7, "train", 777, crosses)
            pairs = training_pairs([ep], "e2e4")
            self.assertEqual([len(pair) for pair in pairs], [2, 2])
            for pair, probes in zip(pairs, (ep.probes[:2], ep.probes[2:4]), strict=True):
                for (prompt, label), probe in zip(pair, probes, strict=True):
                    visible = [r for r in ep.records if r.recorded_at <= probe.query.known_at]
                    expected, options = choice_prompt(visible, probe.query)
                    self.assertEqual(prompt, expected)
                    self.assertEqual(options[label], probe.gold_id)
                    self.assertEqual(set(options.values()), {r.memory_id for r in visible} | {None})
                    self.assertNotIn(probe.query.query_id, prompt)
                    self.assertNotIn(ep.episode_id, prompt)

    def test_reject_held_out_and_external_training(self):
        for split, source in (("dev", "timelinegen"), ("test", "timelinegen"), ("train", "external")):
            with self.assertRaisesRegex(ValueError, "training split"):
                training_pairs([replace(make_world(7, split, 777, True), source=source)])

    def test_change_gold_and_future_record_without_changing_observation(self):
        ep = make_world(7, "train", 777, True)
        q = ep.probes[0].query
        original = choice_prompt(ep.records, q)
        records = tuple(replace(r, value="unseen") if r.recorded_at > q.known_at else r for r in ep.records)
        self.assertEqual(original, choice_prompt(records, q))
        probes = tuple(replace(p, gold_id=None) for p in ep.probes)
        pair = training_pairs([replace(ep, probes=probes)])[0]
        self.assertEqual(pair[0], (original[0], "Z"))


if __name__ == "__main__":
    unittest.main()

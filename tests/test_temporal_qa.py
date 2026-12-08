"""Deterministic temporal-QA scoring and the runner with stub data and a stub model."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from evaluation import temporal_qa


class ScoreTests(unittest.TestCase):
    def test_single_and_set_answers(self):
        self.assertEqual(temporal_qa.score("1998", ["1998"]), {"exact": True, "f1": 1.})
        s = temporal_qa.score("Alexander Smith | Bo", ["Bo", "Alexander Smith"])
        self.assertTrue(s["set_exact"])  # names containing "and" are not split
        self.assertAlmostEqual(temporal_qa.score("Bo", ["Bo", "Cy"])["set_f1"], 2 / 3)


class RunnerTests(unittest.TestCase):
    def test_run_writes_predictions_and_metrics(self):
        items = [{"id": "s1_Q0", "family": "s1", "kind": "q0", "context": "c", "question": "when?", "answers": ["1990"]},
                 {"id": "s2_Q0", "family": "s2", "kind": "q0", "context": "c", "question": "who?", "answers": ["Cy", "Dee"]}]
        stub = lambda prompts, max_new_tokens: ["1990", "Cy | Dee"]  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(temporal_qa.LOADERS, {"tgqa": lambda limit: iter(items)}):
            temporal_qa.run(temporal_qa.parse(["--dataset", "tgqa", "--output", tmp]), stub)
            m = json.loads((Path(tmp) / "tgqa/metrics.json").read_text())
        self.assertEqual((m["exact"]["rate"], m["set_exact"]["rate"], m["families"]), (.5, 1., 2))


if __name__ == "__main__":
    unittest.main()

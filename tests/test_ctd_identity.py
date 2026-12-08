"""Run identity and provenance (review P0 2.4).

A run id covers every config field, the data release, the featurisation and the metric version; a
checkpoint is resumed only with the same identity and encoder revision; a trained run is evaluated
only with the features and encoder revision it was trained with; `--print-run-id` names the run
without training, so scripts never pick a run folder by globbing.
"""
import importlib.util
import unittest

if importlib.util.find_spec("torch") is None:  # the CTD package needs torch (pip install -e ".[ctd]")
    raise unittest.SkipTest("torch is not installed")

import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
from unittest import mock

import torch

from benchmarks.joint_dependency import logic
from sook.ctd import train as train_module
from sook.ctd.encoder import HashEncoder
from sook.ctd.evaluate import evaluate_run
from sook.ctd.train import main, run_id, smoke_config, train


def make_data(folder, n=6):
    for split, k in (("train", n), ("dev", 4), ("calibration", 4), ("test_iid", 4)):
        cases = list(logic.generate_split(split, k, seed=9, twins=False))
        (Path(folder) / f"{split}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        make_data(self.folder)
        self.config = smoke_config(data=str(self.folder), latent=16, rank=4, encoder_dim=32, epochs=1, batch_size=4,
                                   limit=0, checkpoint_every=1000, cache=str(self.folder / "cache"),
                                   test_splits=("test_iid",))

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_id_changes_with_config_data_features_and_metrics(self):
        base = run_id(self.config)
        self.assertEqual(base, run_id(replace(self.config)))
        for change in ({"seed": 42}, {"limit": 3}, {"encoder_revision": "abc"}, {"visibility": "all"}):
            self.assertNotEqual(run_id(replace(self.config, **change)), base, change)
        with mock.patch.object(train_module, "FEATURES", "ctd-features-other"):
            self.assertNotEqual(run_id(self.config), base)
        with mock.patch.object(train_module, "METRICS", "jtd-joint-other"):
            self.assertNotEqual(run_id(self.config), base)
        lines = (self.folder / "train.jsonl").read_text().splitlines()
        (self.folder / "train.jsonl").write_text("\n".join(lines[:-1]) + "\n")      # the data changed
        self.assertNotEqual(run_id(self.config), base)
        (self.folder / "manifest.json").write_text('{"files": {}}')                    # a release manifest decides
        with_manifest = run_id(self.config)
        (self.folder / "manifest.json").write_text('{"files": {"train.jsonl": {}}}')
        self.assertNotEqual(run_id(self.config), with_manifest)

    def test_a_checkpoint_of_other_data_or_encoder_revision_is_refused(self):
        first = train(self.config, self.folder / "runs", max_steps=1)
        saved = first / "checkpoints" / "last.pt"
        self.assertEqual(json.loads((first / "provenance.json").read_text())["features"], train_module.FEATURES)
        with mock.patch.object(HashEncoder, "revision", "v-other"):      # same id, other encoder revision
            with self.assertRaises(RuntimeError):
                train(self.config, self.folder / "runs", max_steps=2)
        make_data(self.folder, n=5)                                       # other data: another id ...
        moved = self.folder / "runs" / run_id(self.config) / "checkpoints"
        self.assertNotEqual(moved.parent, first)
        moved.mkdir(parents=True)
        (moved / "last.pt").write_bytes(saved.read_bytes())               # ... and its checkpoint is refused
        with self.assertRaises(RuntimeError):
            train(self.config, self.folder / "runs", max_steps=2)

    def test_evaluation_refuses_runs_of_other_features(self):
        run = train(self.config, self.folder / "runs")
        prov = json.loads((run / "provenance.json").read_text())
        self.assertTrue(prov["data_files"] is None and prov["identity"]["data"])
        evaluate_run(run, "structured", splits=["test_iid"])
        prov["features"] = "ctd-features-v1"
        (run / "provenance.json").write_text(json.dumps(prov))
        with self.assertRaises(RuntimeError):
            evaluate_run(run, "structured", splits=["test_iid"])

    def test_print_run_id_trains_nothing(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(["--smoke", "--print-run-id", "--output", str(self.folder / "runs"), "--set",
                  f'data="{self.folder}"', "latent=16", "rank=4", "encoder_dim=32", "epochs=1", "batch_size=4",
                  "limit=0", f'cache="{self.folder / "cache"}"', 'test_splits=["test_iid"]'])
        self.assertEqual(out.getvalue().strip(), run_id(replace(self.config, checkpoint_every=10)))
        self.assertFalse((self.folder / "runs").exists())


if __name__ == "__main__":
    unittest.main()

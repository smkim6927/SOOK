"""An interrupted CTD run ends exactly where an uninterrupted one does (review P0 2.2).

For each objective the run is stopped part-way (mid-epoch, or exactly at the end of representation
pretraining) and resumed from last.pt; the final weights, the best checkpoint and every reported
metric must equal those of the run that was never stopped. TPOUR's frozen reference is the initial
projection and set preference's frozen reference is the reasoner as the reasoning stage began, so a
resume that rebuilt either from already-trained weights would change the result.
"""
import importlib.util
import unittest

if importlib.util.find_spec("torch") is None:  # the CTD package needs torch (pip install -e ".[ctd]")
    raise unittest.SkipTest("torch is not installed")

import json
from pathlib import Path
import tempfile
from unittest import mock

import torch

from benchmarks.joint_dependency import logic
from sook.ctd import train as train_module
from sook.ctd.train import smoke_config, train

REGIMES = {  # name: (config overrides, step at which the first attempt stops)
    "joint_ce": ({}, 3),
    "contrastive": ({"representation": "contrastive", "pretrain_epochs": 1}, 1),
    "tpour": ({"representation": "tpour", "pretrain_epochs": 2}, 3),
    "set_preference": ({"set_preference": 0.5}, 3),
    "pretrain_to_reason": ({"representation": "tpour", "pretrain_epochs": 1, "set_preference": 0.5}, 2),
}


def make_data(folder):
    for split, n in (("train", 8), ("dev", 4), ("calibration", 4), ("test_iid", 4)):
        cases = list(logic.generate_split(split, n, seed=7, twins=False))
        (Path(folder) / f"{split}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")


class ResumeTests(unittest.TestCase):
    def check(self, name):
        overrides, stop = REGIMES[name]
        with tempfile.TemporaryDirectory() as tmp:
            make_data(tmp)
            config = smoke_config(data=tmp, latent=16, rank=4, encoder_dim=32, epochs=2, batch_size=4, limit=0,
                                  checkpoint_every=1000, cache=str(Path(tmp) / "cache"), test_splits=("test_iid",),
                                  **overrides)
            whole = train(config, Path(tmp) / "whole")
            first = train(config, Path(tmp) / "parts", max_steps=stop)
            saved = torch.load(first / "checkpoints" / "last.pt", weights_only=False)
            self.assertEqual(saved["step"], stop)
            if config.set_preference > 0 and saved["stage"] == "reason":
                self.assertIn("reasoner", saved["references"])
            if config.representation == "tpour":
                self.assertIn("projection", saved["references"])
            parts = train(config, Path(tmp) / "parts")
            self.assertEqual(whole.name, parts.name)
            for ckpt in ("last.pt", "best.pt"):
                a = torch.load(whole / "checkpoints" / ckpt, weights_only=False)["model"]
                b = torch.load(parts / "checkpoints" / ckpt, weights_only=False)["model"]
                for k in a:
                    self.assertTrue(torch.equal(a[k], b[k]), (name, ckpt, k))
            a, b = (json.loads((f / "summary.json").read_text()) for f in (whole, parts))
            self.assertEqual(a, b, name)

    def test_an_interrupted_dev_evaluation_is_redone_not_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_data(tmp)
            config = smoke_config(data=tmp, latent=16, rank=4, encoder_dim=32, epochs=2, batch_size=4, limit=0,
                                  checkpoint_every=1000, cache=str(Path(tmp) / "cache"), test_splits=("test_iid",))
            whole = train(config, Path(tmp) / "whole")

            def interrupted(*args, **kwargs):
                raise KeyboardInterrupt
            with mock.patch.object(train_module, "evaluate", interrupted):
                with self.assertRaises(KeyboardInterrupt):     # stopped during the first dev evaluation
                    train(config, Path(tmp) / "parts")
            last = Path(tmp) / "parts" / whole.name / "checkpoints" / "last.pt"
            self.assertTrue(not last.exists() or torch.load(last, weights_only=False)["epoch"] == 0)
            parts = train(config, Path(tmp) / "parts")
            a, b = (json.loads((f / "summary.json").read_text()) for f in (whole, parts))
            self.assertEqual(a, b)

    def test_joint_cross_entropy(self):
        self.check("joint_ce")

    def test_contrastive_pretraining(self):
        self.check("contrastive")

    def test_tpour_pretraining_keeps_the_initial_reference(self):
        self.check("tpour")

    def test_set_preference_keeps_its_reference(self):
        self.check("set_preference")

    def test_resume_across_the_pretraining_to_reasoning_boundary(self):
        self.check("pretrain_to_reason")


if __name__ == "__main__":
    unittest.main()

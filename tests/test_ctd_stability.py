"""Finite values and gradients on degenerate inputs (review P0 2.3).

Padding with -inf, rules without an acceptable candidate, rules without a wrong candidate, evidence
sets of padding only, rules whose only candidate is "insufficient", and cases without any usable
record (an unusable transcription) must give finite losses and finite gradients; an invalid input is
counted and scored as wrong, never dropped.
"""
import importlib.util
import unittest

if importlib.util.find_spec("torch") is None:  # the CTD package needs torch (pip install -e ".[ctd]")
    raise unittest.SkipTest("torch is not installed")

import copy
import tempfile

import torch

from benchmarks.joint_dependency import logic
from sook.ctd import losses
from sook.ctd.data import load_examples
from sook.ctd.encoder import EmbeddingCache, HashEncoder
from sook.ctd.evaluate import evaluate
from sook.ctd.interactions import build_interaction
from sook.ctd.model import CTDModel, collate
from sook.ctd.train import reasoning_loss, smoke_config

KINDS = ("unary", "bilinear", "mlp", "attention", "higher_order")
INF = float("-inf")


def all_finite(tensors):
    return all(t is None or bool(torch.isfinite(t).all()) for t in tensors)


class LossTests(unittest.TestCase):
    def setUp(self):
        # rule 0: normal; 1: no acceptable candidate; 2: no wrong candidate; 3: padding only
        self.logits = torch.tensor([[1.0, 2.0, INF], [0.5, INF, INF], [3.0, INF, INF], [INF, INF, INF]],
                                   requires_grad=True)
        self.positives = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        self.case = torch.tensor([0, 0, 1, 1])

    def check(self, loss):
        self.assertTrue(torch.isfinite(loss), float(loss))
        grad, = torch.autograd.grad(loss, self.logits, allow_unused=True, retain_graph=True)
        self.assertTrue(grad is None or bool(torch.isfinite(grad).all()))

    def test_version_losses_stay_finite(self):
        self.check(losses.joint_ce(self.logits, self.positives, self.case))
        self.check(losses.multi_positive(self.logits, self.positives))
        self.check(losses.set_preference(self.logits, self.positives, self.logits.detach() * 0.5))

    def test_batches_with_nothing_to_learn_give_zero_not_nan(self):
        for rows in ([1, 3], [2, 3], [3]):     # no acceptable candidate / no wrong candidate / padding only
            lg, ps, case = self.logits[rows], self.positives[rows], self.case[rows]
            for loss in (losses.joint_ce(lg, ps, case), losses.multi_positive(lg, ps),
                         losses.set_preference(lg, ps, lg.detach())):
                self.assertEqual(float(loss.detach()), 0.0)
                self.check(loss)

    def test_evidence_loss_with_padding_only(self):
        logits = torch.zeros(2, 3, requires_grad=True)
        mask = torch.zeros(2, 3, dtype=torch.bool)
        loss = losses.evidence_loss(logits, torch.ones(2, 3), mask, torch.tensor([[1.0, 0.0]]), torch.tensor([[0, 1]]))
        self.assertEqual(float(loss.detach()), 0.0)
        self.assertTrue(all_finite(torch.autograd.grad(loss, logits, allow_unused=True)))

    def test_contrastive_losses_with_excluded_documents(self):
        q, d = torch.randn(3, 8, requires_grad=True), torch.randn(4, 8, requires_grad=True)
        allowed = torch.tensor([[True, False, False, False], [True, True, False, True], [False, False, True, True]])
        hard = torch.tensor([[False] * 4, [True, False, False, True], [False, False, False, True]])
        for loss in (losses.info_nce(q, d, torch.tensor([0, 1, 2]), allowed)[0],
                     losses.tpour(q, d, torch.tensor([0, 1, 2]), allowed, hard, torch.randn(3, 4))):
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all_finite(torch.autograd.grad(loss, (q, d))))


class InteractionTests(unittest.TestCase):
    def test_rows_of_padding_only(self):
        for kind in KINDS:
            torch.manual_seed(0)
            module = build_interaction(kind, 8, rank=4, max_order=3, heads=2, layers=1)
            x = torch.randn(3, 5, 8, requires_grad=True)
            mask = torch.tensor([[True] * 5, [False] * 5, [True, False, False, False, False]])
            out = module(x, mask)
            self.assertTrue(all_finite([out]), kind)
            grads = torch.autograd.grad(out.sum(), [x, *module.parameters()], allow_unused=True)
            self.assertTrue(all_finite(grads), kind)


class ModelTests(unittest.TestCase):
    def test_degenerate_cases_train_and_are_scored_as_wrong(self):
        cases = list(logic.generate_split("dev", 6, seed=8, twins=False))
        only_insufficient = copy.deepcopy(cases[1])
        for r in only_insufficient["input"]["rules"]:          # no version issued by the cutoff
            for v in r["versions"]:
                v["promulgated"] = "2099-01-01"
        only_insufficient["input"]["question"]["known_at"] = "2098-01-01"
        broken = {c["case_id"]: (None if i % 2 else c["input"]) for i, c in enumerate(cases)}
        examples = load_examples(cases, transcriptions=broken) + load_examples([only_insufficient])
        self.assertEqual(sum(not ex.valid for ex in examples), 3)
        cache = EmbeddingCache(HashEncoder(32), tempfile.mkdtemp())
        torch.manual_seed(0)
        config = smoke_config(latent=16, rank=4, encoder_dim=32, set_preference=0.5, loss="multi_positive")
        for kind in KINDS:
            model = CTDModel(32, config.__class__(**{**config.to_dict(), "interaction": kind}))
            batch = collate(examples, cache)
            loss, parts = reasoning_loss(model, batch, config, model)
            loss.backward()
            self.assertTrue(torch.isfinite(loss), (kind, parts))
            self.assertTrue(all_finite([p.grad for p in model.parameters()]), kind)
            only_invalid = collate([ex for ex in examples if not ex.valid], cache)
            out = model(only_invalid)
            self.assertTrue(all_finite([out["decision"], out["case"]]), kind)
        rows, metrics, _ = evaluate(model.eval(), cases + [only_insufficient], examples, cache)
        self.assertEqual(metrics["inputs"], {"cases": 7, "invalid": 3})
        self.assertEqual(len(rows), 7)                         # invalid inputs stay in the denominator
        invalid = {ex.case_id for ex in examples if not ex.valid}
        self.assertFalse(any(r["joint"] for r in rows if r["case_id"] in invalid))


if __name__ == "__main__":
    unittest.main()

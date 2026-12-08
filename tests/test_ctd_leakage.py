"""CTD inputs never carry future information or gold (review P0 2.1 and the leakage tests of section 6).

Future information: with visibility as_known, editing what is not yet known at the question's cutoff
(an event logged later, a version issued later, an exemption clause or reference of such a version,
a correction logged later) changes neither the featurised case (candidates, items, numbers, texts,
dependency levels) nor a reasoner's logits and predictions. The test cases are built so that every
edit would matter if the record were known (checked with visibility "all").
Gold: replacing gold answers, evidence, decisions, factors, counterfactual labels and metadata
changes neither; the model's forward pass ignores the batch's targets.
"""
import importlib.util
import unittest

if importlib.util.find_spec("torch") is None:  # the CTD package needs torch (pip install -e ".[ctd]")
    raise unittest.SkipTest("torch is not installed")

import copy
from datetime import date, timedelta
import tempfile

import torch

from benchmarks.joint_dependency import logic
from sook.ctd import audit
from sook.ctd.data import INSUFFICIENT, item_texts, load_examples, observe
from sook.ctd.encoder import EmbeddingCache, HashEncoder
from sook.ctd.model import CTDModel, collate
from sook.ctd.train import smoke_config


def day(text, days):
    return (date.fromisoformat(text) + timedelta(days=days)).isoformat()


def with_cutoff(case):
    """A copy of `case` whose question has a cutoff that hides the last-issued version of every
    rule (one of them carrying an exemption clause that names another rule), and whose first asked
    rule's anchor event is logged after the cutoff."""
    case = copy.deepcopy(case)
    data = case["input"]
    rules = data["rules"]
    last = max(v["promulgated"] for r in rules for v in r["versions"])
    first = min(v["promulgated"] for r in rules for v in r["versions"])
    for r in rules:  # the latest version of every rule is issued after the cutoff
        top = max(r["versions"], key=lambda v: v["promulgated"])
        top["promulgated"] = day(last, 30)
    cut = day(last, 10)
    if cut <= first:
        cut = day(first, 1)
    data["question"]["known_at"] = cut
    owner = rules[0]
    hidden = max(owner["versions"], key=lambda v: v["promulgated"])
    other = next((r["id"] for r in rules if r["id"] != owner["id"]), owner["id"])
    hidden["clause"] = {"id": "X97", "type": "exemption", "rule": other}
    anchor = next(r["anchor"] for r in rules if r["id"] == data["question"]["rules"][0])
    for e in data["events"]:
        if e["id"] == anchor:
            e["recorded"] = day(cut, 5)
    return case


class FutureInformationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cases = list(logic.generate_split("test_ood_depth", 10, seed=3)) + list(logic.generate_split("train", 10, seed=3))
        cls.cases = [with_cutoff(c) for c in cases]
        cls.probe = audit.Probe()

    def test_edits_of_hidden_records_change_nothing_the_model_reads(self):
        result = audit.audit(self.cases, probe=self.probe)
        for name in audit.EDITS:
            row = result[name]
            self.assertGreater(row["cases"], 0, name)
            self.assertEqual(row["changed"], 0, (name, row["examples"]))
            self.assertGreater(row["visible_in_all"], 0, name)   # the edit would matter if the record were known

    def test_dependency_levels_come_from_visible_versions(self):
        differs = 0
        for case in self.cases:
            data = case["input"]
            cut = data["question"]["known_at"]
            names = lambda keep: {r["id"]: sorted({v["clause"]["rule"] for v in r["versions"] if keep(v) and v["clause"]  # noqa: E731
                                                   and v["clause"]["type"] == "exemption"}) for r in data["rules"]}
            visible, every = names(lambda v: v["promulgated"] <= cut), names(lambda v: True)
            seen = observe(data, item_texts(case["nl"]["en"]))
            self.assertEqual(seen.refs, {rid: visible[rid] for rid in seen.rules})
            differs += visible != every
        self.assertGreater(differs, 0)   # hidden exemption clauses exist, and are not counted

    def test_hidden_records_are_neither_named_nor_shown(self):
        for case in self.cases:
            data = case["input"]
            cut = data["question"]["known_at"]
            seen = observe(data, item_texts(case["nl"]["en"]))
            items = {it.key for g in seen.groups.values() for c in g for it in c.items}
            hidden_versions = {v["id"] for r in data["rules"] for v in r["versions"] if v["promulgated"] > cut}
            self.assertFalse(hidden_versions & items)
            self.assertFalse(hidden_versions & set(seen.texts))
            self.assertLessEqual(set(seen.texts), items | set(seen.rules))
            late = {e["id"] for e in data["events"] if e["recorded"] > cut}
            for key in late & set(seen.texts):    # named by a visible rule: a placeholder, not its line
                self.assertEqual(seen.texts[key], f"{key}: unknown at the cutoff")
            for group in seen.groups.values():
                self.assertEqual(group[-1].version, INSUFFICIENT)
                self.assertFalse({c.version for c in group} & hidden_versions)


class GoldTests(unittest.TestCase):
    def test_gold_and_metadata_never_reach_inputs_logits_or_predictions(self):
        cases = list(logic.generate_split("dev", 12, seed=5)) + [with_cutoff(c) for c in logic.generate_split("dev", 6, seed=6)]
        result = audit.audit(cases)
        self.assertEqual(result["gold"]["cases"], len(cases))
        self.assertEqual(result["gold"]["changed"], 0, result["gold"]["examples"])
        self.assertEqual(result["gold"]["visible_in_all"], len(cases))  # while the targets did change

    def test_forward_ignores_the_batch_targets(self):
        cases = list(logic.generate_split("dev", 8, seed=5))
        cache = EmbeddingCache(HashEncoder(32), tempfile.mkdtemp())
        torch.manual_seed(0)
        model = CTDModel(32, smoke_config(latent=16, rank=4, encoder_dim=32, dropout=0.0)).eval()
        batch = collate(load_examples(cases), cache)
        before = model(batch)
        batch.positives, batch.evidence = torch.rand_like(batch.positives), torch.rand_like(batch.evidence)
        batch.d1, batch.d2 = torch.zeros_like(batch.d1), torch.ones_like(batch.d2)
        after = model(batch)
        for key in ("logits", "decision", "evidence", "case"):
            self.assertTrue(torch.equal(before[key], after[key]), key)


if __name__ == "__main__":
    unittest.main()

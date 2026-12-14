"""CFR (docs/38): corruption, flags, repair prompts, confidence targets, the RLCR reward, calibration and
repair metrics, and the own-draft sampler; no model needed."""
import json
from pathlib import Path
from random import Random
import tempfile
import unittest
from unittest import mock

from sook.lm import cfr as C
from sook.lm import drafts as D
from sook.lm.data import render
from tests.test_lm import tiny_examples


def text_of(ex, values, confidence=None):
    """A reply object rendered like the model's answer, with `values` in place of gold."""
    versions = {r: values.get(r, ex["gold"][r]) for r in ex["answer"]["versions"]}
    decisions = {}
    for d in ex["answer"]["decisions"]:
        label, amount = values.get(d, ex["gold"][d])
        decisions[d] = {"label": label, "amount": amount}
    body = {"versions": versions, "decisions": decisions}
    if confidence is not None:
        body["confidence"] = confidence
    return render(body)


def wrong_value(value):
    return ["not a label", -1] if isinstance(value, list) else "v999"


class CorruptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ex, cls.pairs = tiny_examples()
        cls.by = {e["id"]: e for e in cls.ex}

    def world(self):
        p = next(p for p in self.pairs if p["change"] and self.by[p["a"]]["negatives"])
        a, b = self.by[p["a"]], self.by[p["b"]]
        own = {"failures": [{f: wrong_value(a["gold"][f]) for f in a["fields"][:1]}]}
        return a, C.library(a, own, {f: b["gold"][f] for f in p["change"]})

    def test_corrupt(self):
        w, lib = self.world()
        self.assertTrue(all(lib[s] for s in ("own", "shortcut", "twin")))
        allowed = {f: {json.dumps(x[f]) for s in lib.values() for x in s if f in x} | {json.dumps(C.MASK)}
                   for f in w["fields"]}
        copies, sources = 0, set()
        for i in range(300):
            values, corrupted, masked, source = C.corrupt(w, lib, Random(i))
            sources.add(source)
            if source == "copy":
                copies += 1
                self.assertEqual(values, {f: w["gold"][f] for f in w["fields"]})
                continue
            self.assertTrue(corrupted, source)
            self.assertLessEqual(masked, corrupted)
            for f in corrupted:
                self.assertNotEqual(values[f], w["gold"][f])
                self.assertIn(json.dumps(values[f]), allowed[f])
        self.assertTrue(30 < copies < 100, copies)  # P_COPY = 0.2 of 300
        self.assertEqual(sources, {"copy", "own", "shortcut", "twin", "mask"})

    def test_without_own(self):
        w, lib = self.world()
        lib["own"] = []
        sources = {C.corrupt(w, lib, Random(i))[3] for i in range(200)}
        self.assertNotIn("own", sources)
        self.assertEqual(C.library(w, {"failures": [{w["fields"][0]: wrong_value(w["gold"][w["fields"][0]])}]},
                                   None, own=False)["own"], [])

    def test_flags(self):
        w, lib = self.world()
        for i in range(100):
            rng = Random(i)
            values, corrupted, masked, _ = C.corrupt(w, lib, rng)
            flags = C.training_flags(w, corrupted, masked, rng)
            self.assertLessEqual(masked, set(flags))
            self.assertEqual(flags, [f for f in w["fields"] if f in flags])  # answer order
        self.assertEqual(C.training_flags(w, set(), set(), Random(0), everything=True), w["fields"])
        conf = {f: 0.9 for f in w["fields"]}
        conf[w["fields"][0]] = 0.2
        conf[w["fields"][-1]] = None
        self.assertEqual(C.confidence_flags(w["fields"], conf, 0.5), sorted({w["fields"][0], w["fields"][-1]},
                                                                            key=w["fields"].index))

    def test_repair_prompt_and_spans(self):
        w = self.ex[0]
        values = {f: w["gold"][f] for f in w["fields"]}
        values[w["fields"][0]] = C.MASK
        text = C.repair_prompt(w, values, [w["fields"][0]])
        self.assertTrue(text.startswith(w["prompt"] + "\n\n"))
        self.assertIn(f"Outputs to re-check: {w['fields'][0]}", text)
        draft = json.loads(text.split("Draft answer to re-check:\n")[1].split("\n")[0])
        self.assertEqual(draft["versions"].get(w["fields"][0], draft["decisions"].get(w["fields"][0])),
                         C.MASK if w["fields"][0] in w["answer"]["versions"] else {"label": C.MASK, "amount": C.MASK})
        target = text_of(w, {})
        spans = C.value_spans(target, w["fields"])
        for f, (a, b) in spans.items():
            value = json.loads(target[a:b])
            self.assertEqual(value if not isinstance(value, dict) else [value["label"], value["amount"]], w["gold"][f])
        weights = C.token_weights([(0, 3), (3, 8), (8, 9)], {"R1": (4, 6)}, 1.0)
        self.assertEqual(weights, [1.0, 2.0, 1.0])

    def test_confidence(self):
        self.assertEqual([C.confidence_target(c, 4) for c in (0, 2, 4)], [0.17, 0.5, 0.83])
        w = self.ex[0]
        obj = {"confidence": {w["fields"][0]: "0.7", **{f: 1.5 for f in w["fields"][1:]}}}
        conf = C.confidence_of(obj, w["fields"])
        self.assertEqual(conf[w["fields"][0]], 0.7)
        self.assertTrue(all(conf[f] is None for f in w["fields"][1:]))
        self.assertEqual(C.confidence_of(None, w["fields"]), dict.fromkeys(w["fields"]))

    def test_rlcr(self):
        w = self.ex[0]
        n = len(w["fields"])
        full = lambda q: {f: q for f in w["fields"]}  # noqa: E731
        self.assertEqual(C.reward_rlcr(w, text_of(w, {}, full(1.0))), 1.0)
        self.assertAlmostEqual(C.reward_rlcr(w, text_of(w, {}, full(0.5))), 0.75)
        one = w["fields"][0]
        bad = text_of(w, {one: wrong_value(w["gold"][one])}, full(1.0))
        self.assertAlmostEqual(C.reward_rlcr(w, bad), (n - 1 - 1) / n)  # the wrong output: 0 - (1 - 0)^2
        self.assertAlmostEqual(C.reward_rlcr(w, text_of(w, {})), 0.0)  # no confidence: Brier 1 everywhere
        self.assertEqual(C.reward_rlcr(w, "no json here"), -1.0)

    def test_draft_record(self):
        w = self.ex[0]
        one = w["fields"][0]
        replies = [text_of(w, {}), text_of(w, {one: wrong_value(w["gold"][one])}), "garbage"]
        rec = C.draft_record(w, replies)
        self.assertEqual(rec["correct"][one], 1)
        self.assertTrue(all(rec["correct"][f] == 2 for f in w["fields"][1:]))
        self.assertEqual(rec["failures"], [{one: wrong_value(w["gold"][one])}])
        self.assertEqual((rec["unparsed"], rec["confidence"][one]), (1, C.confidence_target(1, 3)))


class MetricTests(unittest.TestCase):
    def test_calibration(self):
        perfect = C.calibration([(1.0, True)] * 3 + [(0.0, False)] * 2)
        self.assertEqual((perfect["ece"], perfect["brier"]), (0, 0))
        self.assertAlmostEqual(perfect["aurc"], 2 * (2 / 5) / 5)  # the two tied errors enter together
        inverted = C.calibration([(0.0, True)] * 3 + [(1.0, False)] * 2)
        self.assertGreater(inverted["aurc"], perfect["aurc"])
        mid = C.calibration([(0.8, True)] * 4 + [(0.8, False), (None, True)])  # a missing confidence counts as 0
        self.assertAlmostEqual(mid["ece"], 1 / 6)
        self.assertAlmostEqual(mid["brier"], (4 * 0.04 + 0.64 + 1) / 6)
        self.assertEqual(mid["missing"], 1)
        tie = [(0.8, False), (0.8, True), (0.3, False)]
        self.assertAlmostEqual(C.calibration(tie)["aurc"], C.calibration(tie[1::-1] + tie[2:])["aurc"])  # tie order
        over = C.calibration([(0.9, False)] * 2)
        self.assertAlmostEqual(over["ece"], 0.9)
        self.assertIsNone(C.calibration([(None, True)])["ece"])

    def test_repair_rates(self):
        ex = [{"id": "a", "gold": {"R1": "v1", "R2": "v2", "D1": ["x", 1]}}]
        draft = {"a": {"R1": "v0", "R2": "v2", "D1": ["y", 1]}}
        final = {"a": {"R1": "v1", "R2": "v9", "D1": ["x", 1]}}
        k = C.repair_counts(ex, draft, final, {"a": ["R1"]})
        rates = C.repair_rates(k)
        self.assertEqual((rates["p"], rates["r"]), (0, 1))          # R1 flagged: wrong, then fixed
        self.assertEqual((rates["b"], rates["s"]), (1, 1))          # R2 broken, D1 rescued
        self.assertEqual((rates["flag_recall"], rates["flag_precision"]), (0.5, 1))
        self.assertEqual(rates["edit_rate"], 1)


class DraftsTests(unittest.TestCase):
    def test_run_and_resume(self):
        ex, _ = tiny_examples()
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "lm"
            data.mkdir()
            (data / "train.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ex))
            run = Path(tmp) / "cad-r17-s1"
            (run / "adapter").mkdir(parents=True)
            by_prompt = {e["prompt"]: e for e in ex}
            calls = []

            def sample(prompts, bar=None):
                calls.append(len(prompts))
                return [[text_of(by_prompt[p], {}), "garbage"] for p in prompts]

            args = D.parse(["--adapter", str(run / "adapter"), "--data", str(data), "--chunk", "3"])
            result = D.run(args, sample=sample)
            self.assertEqual(result["examples"], len(ex))
            self.assertAlmostEqual(result["output_accuracy"], 0.5)
            self.assertTrue((run / "drafts-train.done").exists())
            records = [json.loads(line) for line in (run / "drafts-train.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), len(ex))
            with mock.patch.object(D.cfr, "draft_record", side_effect=AssertionError("nothing to redo")):
                D.run(args, sample=lambda *a, **k: (_ for _ in ()).throw(AssertionError("sampled again")))
            self.assertEqual(sum(calls), len(ex))


class GoldNllMaskTests(unittest.TestCase):
    def test_value_mask_covers_values_only(self):
        from sook.lm.goldnll import value_mask
        text = C.render({"versions": {"R1": "R1.v2"}, "decisions": {"D1": {"label": "grant", "amount": 960}}})
        spans = C.value_spans(text, ["R1", "D1"])
        offsets = [(i, i + 1) for i in range(len(text))]  # one character per token
        mask = value_mask(offsets, spans)
        self.assertEqual(len(mask), len(text) + 1)
        self.assertFalse(mask[-1])  # EOS
        kept = "".join(ch for ch, m in zip(text, mask) if m)
        self.assertEqual(kept, "".join(text[a:b] for a, b in sorted(spans.values())))
        self.assertNotIn("versions", kept)


if __name__ == "__main__":
    unittest.main()

"""CTD neural package: input/target separation, cutoff visibility, interval boundaries, candidate
pools, interaction modules (shape, gradients, padding, permutation, NaN/Inf), losses with several
valid answers, calibration, split isolation, deterministic decoding and checkpoint resumption."""
import importlib.util
import unittest

if importlib.util.find_spec("torch") is None:  # the CTD package needs torch (pip install -e ".[ctd]")
    raise unittest.SkipTest("torch is not installed")

import contextlib
import copy
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile

import torch

from benchmarks.joint_dependency import logic
from benchmarks.joint_dependency.generator import generate_split
from sook.ctd import calibration as calib, losses, probe_time, report
from sook.ctd.data import COL, INSUFFICIENT, ROLES, item_texts, load_examples, observe
from sook.ctd.encoder import EmbeddingCache, HashEncoder
from sook.ctd.evaluate import evaluate_run
from sook.ctd.config import Config
from sook.ctd.interactions import build_interaction, parameters
from sook.ctd.model import CTDModel, collate
from sook.ctd.reasoner import decode
from sook.ctd.train import run_id, smoke_config, train

KINDS = ("unary", "bilinear", "mlp", "attention", "higher_order")


def features(observed):
    """Everything a model sees of a case, as plain data."""
    return {"rules": observed.rules, "level": observed.level, "texts": observed.texts,
            "groups": {r: [(c.version, c.passes, [(i.key, i.role, i.op, i.numeric, i.ref_rule) for i in c.items])
                           for c in g] for r, g in observed.groups.items()}}


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = list(logic.generate_split("test_ood_depth", 12, seed=4)) + list(generate_split("dev", 12, seed=4))

    def test_gold_never_reaches_the_features(self):
        for case in self.cases:
            before = features(observe(case["input"], item_texts(case["nl"]["en"])))
            poisoned = copy.deepcopy(case)
            for rid in poisoned["gold"]["versions"]:
                poisoned["gold"]["versions"][rid] = "R9.v9"
            poisoned["gold"]["evidence"], poisoned["gold"]["anchors"] = ["E99"], {}
            poisoned["factors"], poisoned["edit"] = {"order": 99}, {"must_change": ["R1"]}
            ex = load_examples([case])[0]
            self.assertEqual(features(ex.observed), before)
            self.assertEqual(features(load_examples([{**poisoned, "gold": case["gold"]}])[0].observed), before)

    def test_records_logged_after_the_cutoff_are_invisible(self):
        found = 0
        for case in list(logic.generate_split("train", 36, seed=4)):
            data = case["input"]
            cut = data["question"]["known_at"]
            late = [e for e in data["events"] if cut and e["recorded"] > cut and e["date"]]
            if not late:
                continue
            found += 1
            texts = item_texts(case["nl"]["en"])
            before = features(observe(data, texts))
            moved = copy.deepcopy(data)
            for e in moved["events"]:
                if e in late or any(e["id"] == x["id"] for x in late):
                    e["date"] = "1999-01-01"
            fake_texts = {k: (v.replace(next(x["date"] for x in late if x["id"] == k), "1999-01-01") if k in
                              {x["id"] for x in late} else v) for k, v in texts.items()}
            self.assertEqual(features(observe(moved, fake_texts)), before)
            everything = observe(data, texts, "all")
            read = {it.key for g in everything.groups.values() for c in g for it in c.items}
            if read & {x["id"] for x in late}:  # a rule reads the event: with every record known, the move shows
                self.assertNotEqual(features(observe(moved, fake_texts, "all")), features(everything))
        self.assertGreater(found, 0)   # tests/test_ctd_leakage.py covers late events that a rule reads

    def test_interval_boundaries(self):
        case = next(c for c in self.cases if c["input"]["rules"][0]["versions"][1:])
        data = copy.deepcopy(case["input"])
        r = data["rules"][0]
        v = r["versions"][1]
        anchor = next(e for e in data["events"] if e["id"] == r["anchor"])
        data["question"]["known_at"] = None
        start = v["effective_from"]
        for date, sign in ((start, 0.0), ("1990-01-01", -1.0)):
            anchor["date"] = date
            ob = observe(data, {})
            cand = next(c for c in ob.groups[r["id"]] if c.version == v["id"])
            item = next(i for i in cand.items if i.role == ROLES.index("anchor"))
            self.assertEqual(item.numeric[COL["candidate_start_sign"]], sign)  # on the start day: not before
            self.assertEqual(item.numeric[COL["candidate_start_missing"]], 0.0)

    def test_candidates_are_visible_versions_and_recall_is_complete(self):
        for ex, case in zip(load_examples(self.cases), self.cases):
            cut = case["input"]["question"]["known_at"]
            for rid in ex.observed.rules:
                pool = [c.version for c in ex.observed.groups[rid]]
                self.assertEqual(pool[-1], INSUFFICIENT)
                rule = next(r for r in case["input"]["rules"] if r["id"] == rid)
                issued = {v["id"]: v["promulgated"] for v in rule["versions"]}
                self.assertTrue(all(cut is None or issued[v] <= cut for v in pool[:-1]))
                self.assertIn(case["gold"]["versions"][rid], pool)


class InteractionTests(unittest.TestCase):
    def test_shapes_gradients_padding_permutation_and_finiteness(self):
        torch.manual_seed(0)
        x = torch.randn(4, 9, 32, requires_grad=True)
        mask = torch.tensor([[1] * 9, [1] * 5 + [0] * 4, [1] + [0] * 8, [0] * 9], dtype=torch.bool)
        for kind in KINDS:
            m = build_interaction(kind, 32, rank=4, max_order=4, heads=4, layers=1, dropout=0.0).eval()
            s = m(x, mask)
            self.assertEqual(s.shape, (4,), kind)
            self.assertTrue(torch.isfinite(s).all(), kind)              # an empty set is finite too
            s[:3].sum().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()), kind)
            with torch.no_grad():
                perm = torch.randperm(5)
                x2 = x.detach().clone()
                x2[1, :5] = x2[1, perm]
                self.assertTrue(torch.allclose(m(x2, mask), m(x.detach(), mask), atol=1e-5), kind)
                pad = torch.cat([x.detach(), 1e3 * torch.randn(4, 3, 32)], 1)
                pmask = torch.cat([mask, torch.zeros(4, 3, dtype=torch.bool)], 1)
                self.assertTrue(torch.allclose(m(pad, pmask), m(x.detach(), mask), atol=1e-4), kind)
                self.assertTrue(torch.isfinite(m(1e4 * x.detach(), mask)).all(), kind)
            x.grad = None

    def test_a_budget_sizes_every_kind_and_keeps_the_interface(self):
        torch.manual_seed(0)
        x = torch.randn(3, 7, 32)
        mask = torch.tensor([[1] * 7, [1] * 4 + [0] * 3, [0] * 7], dtype=torch.bool)
        for kind in KINDS:
            m = build_interaction(kind, 32, max_order=4, heads=4, layers=1, dropout=0.0, budget=20000).eval()
            self.assertLess(abs(parameters(m) - 20000) / 20000, 0.03, kind)
            with torch.no_grad():
                s = m(x, mask)
                self.assertEqual(s.shape, (3,), kind)
                self.assertTrue(torch.isfinite(s).all(), kind)
                x2 = x.clone()
                x2[0] = x2[0, torch.randperm(7)]
                self.assertTrue(torch.allclose(m(x2, mask), s, atol=1e-5), kind)
        self.assertEqual(Config().to_dict().get("interaction_budget", 0), 0)  # older run ids are unchanged
        self.assertNotIn("-b", run_id(Config()).split("-s")[0])
        self.assertIn("-higher_order-b20000-", run_id(Config(interaction_budget=20000)))

    def test_higher_order_terms_are_means_of_k_products(self):
        m = build_interaction("higher_order", 3, rank=1, max_order=3)
        with torch.no_grad():
            m.factor.weight.copy_(torch.tensor([[1.0, 0.0, 0.0]]))
            m.factor.bias.zero_()
        x = torch.tensor([[[0.5, 0, 0], [0.2, 0, 0], [0.9, 0, 0], [0.0, 0, 0]]])
        a = torch.tanh(torch.tensor([0.5, 0.2, 0.9]))
        e2 = (a[0] * a[1] + a[0] * a[2] + a[1] * a[2]) / 3
        mask = torch.tensor([[True, True, True, False]])
        captured = {}
        m.mix.register_forward_hook(lambda mod, inp, out: captured.setdefault("x", inp[0]))
        m(x, mask)
        self.assertAlmostEqual(float(captured["x"][0, 1]), float(e2), places=5)


class LossTests(unittest.TestCase):
    def test_every_valid_answer_is_a_positive(self):
        logits = torch.tensor([[2.0, 2.0, -1.0, float("-inf")]], requires_grad=True)
        positives = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        loss = losses.multi_positive(logits, positives)
        loss.backward()
        self.assertLess(float(logits.grad[0, 0]), 0.01)   # no push down on either valid candidate
        self.assertLess(float(logits.grad[0, 1]), 0.01)
        self.assertGreater(float(logits.grad[0, 2]), 0)
        q, d = torch.randn(1, 8, requires_grad=True), torch.randn(3, 8)
        allowed = torch.tensor([[True, False, True]])       # doc 1: another acceptable version
        ce, scores = losses.info_nce(q, d, torch.tensor([0]), allowed)
        self.assertEqual(float(torch.softmax(scores, -1)[0, 1]), 0.0)   # excluded: probability 0 (finite mask)
        self.assertTrue(torch.isfinite(ce))

    def test_preference_and_set_preference(self):
        self.assertLess(float(losses.preference(torch.tensor([2.0]), torch.tensor([0.0]))),
                        float(losses.preference(torch.tensor([0.0]), torch.tensor([2.0]))))
        same = losses.preference(torch.tensor([2.0]), torch.tensor([0.0]), torch.tensor([2.0]), torch.tensor([0.0]))
        self.assertAlmostEqual(float(same), float(torch.log(torch.tensor(2.0))), places=5)  # no change vs reference
        logits = torch.tensor([[1.0, 3.0, float("-inf")]])
        self.assertTrue(torch.isfinite(losses.set_preference(logits, torch.tensor([[1.0, 0.0, 0.0]]), logits.clone())))


class CalibrationTests(unittest.TestCase):
    def test_reports_and_fitted_calibrators_stay_in_range(self):
        torch.manual_seed(0)
        logits = [torch.randn(3, 4) * 3 for _ in range(50)]
        feats = calib.features(logits)
        self.assertTrue(torch.isfinite(feats).all())
        correct = (feats[:, 0] > feats[:, 0].median()).float()
        model = calib.Logistic().fit(feats, correct)
        conf = torch.sigmoid(model(feats)).tolist()
        rep = calib.report(conf, correct.tolist(), bins=15)
        self.assertEqual(rep["ece_bins"], 15)
        self.assertTrue(all(0 <= c <= 1 for c in conf))
        for key in ("brier", "ece", "nll", "aurc", "coverage_at_risk_0.05", "risk_coverage"):
            self.assertIn(key, rep)
        t = calib.fit_temperature(torch.randn(40, 3) * 5, torch.randint(0, 3, (40,)))
        self.assertGreater(t, 0)
        self.assertEqual(calib.report([], []), {"n": 0})


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = list(logic.generate_split("test_ood_depth", 6, seed=4)) + list(logic.generate_split("train", 12, seed=4))
        cls.examples = load_examples(cls.cases)
        cls.cache = EmbeddingCache(HashEncoder(32), tempfile.mkdtemp())

    def test_decoding_is_deterministic_and_item_order_does_not_matter(self):
        config = smoke_config(latent=16, rank=4, encoder_dim=32, dropout=0.0)
        for kind in KINDS:
            torch.manual_seed(0)
            model = CTDModel(32, replace(config, interaction=kind)).eval()
            batch = collate(self.examples, self.cache)
            out1, out2 = model(batch), model(batch)
            self.assertTrue(torch.equal(out1["logits"], out2["logits"]), kind)
            shuffled = copy.deepcopy(self.examples)
            for ex in shuffled:
                for group in ex.observed.groups.values():
                    for cand in group:
                        cand.items.reverse()
            out3 = model(collate(shuffled, self.cache))
            self.assertTrue(torch.allclose(out1["logits"], out3["logits"], atol=1e-5), kind)
            preds = decode(batch, out1)
            self.assertEqual([p["case_id"] for p in preds], [c["case_id"] for c in self.cases])
            self.assertTrue(all(torch.isfinite(o).all() for o in (out1["decision"], out1["evidence"])))


class RunTests(unittest.TestCase):
    def config(self, folder, **kw):
        values = dict(data=str(folder), latent=16, rank=4, encoder_dim=32, epochs=2, batch_size=4, limit=0,
                      checkpoint_every=1000, cache=str(Path(folder) / "cache"), test_splits=("test_iid",))
        return smoke_config(**{**values, **kw})

    def make_data(self, folder):
        for split, n in (("train", 12), ("dev", 6), ("calibration", 6), ("test_iid", 6)):
            cases = list(logic.generate_split(split, n, seed=4, twins=False))
            (Path(folder) / f"{split}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")

    def test_resume_matches_an_uninterrupted_run_and_runs_stay_apart(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.make_data(tmp)
            config = self.config(tmp)
            whole = train(config, Path(tmp) / "a", max_steps=5)
            train(config, Path(tmp) / "b", max_steps=2)
            parts = train(config, Path(tmp) / "b", max_steps=5)
            a = torch.load(whole / "checkpoints" / "last.pt", weights_only=False)
            b = torch.load(parts / "checkpoints" / "last.pt", weights_only=False)
            self.assertEqual(a["step"], b["step"])
            for k in a["model"]:
                self.assertTrue(torch.equal(a["model"][k], b["model"][k]), k)
            other = replace(config, seed=42)
            self.assertNotEqual(run_id(other), run_id(config))
            (Path(tmp) / "b" / run_id(other) / "checkpoints").mkdir(parents=True)
            torch.save(b, Path(tmp) / "b" / run_id(other) / "checkpoints" / "last.pt")
            with self.assertRaises(RuntimeError):            # another configuration's checkpoint is refused
                train(other, Path(tmp) / "b", max_steps=1)

    def test_full_run_writes_neural_and_hybrid_metrics_and_isolates_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.make_data(tmp)
            folder = train(self.config(tmp, epochs=1), Path(tmp) / "runs")
            m = json.loads((folder / "eval" / "test_iid" / "metrics.json").read_text())
            self.assertIn("neural", m)
            self.assertIn("hybrid", m)
            self.assertEqual(m["calibration_fitted_on"], "calibration")
            self.assertEqual(m["candidates"]["recall"], 1.0)
            for method in ("raw", "temperature"):
                self.assertIn(method, m["calibration"])
                for target in ("version", "decision", "hybrid"):
                    self.assertIn(method, m["calibration_targets"][target])
            self.assertTrue(all(":" not in k for k in m["calibration"]))   # the old report keeps its methods
            version = m["calibration_targets"]["version"]["raw"]
            self.assertAlmostEqual(version["accuracy"], m["neural"]["jva"])
            before = (folder / "calibration.pt").read_bytes()
            again = evaluate_run(folder, splits=["test_iid"], recalibrate=True)["test_iid"]
            self.assertEqual((folder / "calibration.pt").read_bytes(), before)        # kept as it was
            self.assertTrue((folder / "calibration-targets.pt").exists())
            self.assertEqual(set(again["calibration_targets"]), {"version", "decision", "hybrid"})
            with self.assertRaises(ValueError):                   # a calibration split may not be trained on
                train(self.config(tmp, calibration_split="train"), Path(tmp) / "bad")


class ProbeTimeTests(unittest.TestCase):
    def test_date_probes_controls_and_extrapolation_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            for split, n in (("train", 60), ("test_iid", 20), ("test_ood_time", 20)):
                cases = list(logic.generate_split(split, n, seed=4, twins=False))
                (Path(tmp) / f"{split}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
            config = Config(data=tmp, encoder="hash", encoder_dim=64, cache=str(Path(tmp) / "cache"))
            r = probe_time.run(config, "train", ["test_iid", "test_ood_time"], 0, Path(tmp) / "out",
                               encode=HashEncoder(64))
            self.assertTrue((Path(tmp) / "out" / "probe-time.md").exists())
        p = r["probes"]
        self.assertGreater(p["parsed"]["date"]["test_ood_time"]["r2"], 0.99)        # the ceiling extrapolates
        self.assertGreater(p["parsed"]["order"]["test_iid"]["accuracy"], 0.95)
        self.assertLess(p["shuffled"]["date"]["test_iid"]["r2"], 0.2)                # chance
        self.assertGreater(p["hash"]["date"]["test_iid"]["r2"], p["shuffled"]["date"]["test_iid"]["r2"])
        self.assertGreater(r["days"]["test_ood_time"][0], r["days"]["fit"][1])        # OOD days lie past the fit


class ReportTests(unittest.TestCase):
    def test_aggregate_gives_mean_and_sd_over_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            for seed, joint in ((911, 0.5), (777, 0.7), (42, 0.6)):
                for kind in ("unary", "higher_order"):
                    run = Path(tmp) / f"{kind}-{seed}"
                    (run / "eval" / "test_iid").mkdir(parents=True)
                    Config(interaction=kind, seed=seed, interaction_budget=1000).save(run / "config.json")
                    (run / "provenance.json").write_text(json.dumps({"parameters": {"interaction": 1000}}))
                    (run / "eval" / "test_iid" / "metrics.json").write_text(json.dumps(
                        {"hybrid": {"joint": {"rate": joint}}}))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                report.main([tmp, "--aggregate"])
        rows = [line for line in out.getvalue().splitlines() if line.startswith("| higher_order")]
        self.assertEqual(len(rows), 2)                     # joint table, then OOD ECE table
        self.assertIn("42, 777, 911", rows[0])
        self.assertIn("0.600 ± 0.100", rows[0])


class TrackTests(unittest.TestCase):
    def test_nl_track_reads_transcriptions_and_is_reported_as_its_own_track(self):
        from evaluation import jtd_llm
        from sook.ctd.evaluate import evaluate_run
        from tests.test_jtd_llm import Stand, transcribe
        with tempfile.TemporaryDirectory() as tmp:
            RunTests.make_data(None, tmp)
            config = RunTests.config(None, tmp, epochs=1)
            folder = train(config, Path(tmp) / "runs")
            cases = [json.loads(line) for line in (Path(tmp) / "test_iid.jsonl").read_text().splitlines()]
            broken = {c["case_id"] for c in cases[::2]}

            def reply(case, prompt):
                obj = transcribe(case["input"])
                if case["case_id"] in broken:  # half the transcriptions lose every rule's versions
                    for r in obj["rules"]:
                        r["versions"] = r["versions"][:1]
                return json.dumps(obj)
            args = jtd_llm.parse(["--data", tmp, "--splits", "test_iid", "--modes", "extract", "--output",
                                  str(Path(tmp) / "llm")])
            jtd_llm.run(args, Stand(cases, reply))
            structured = evaluate_run(folder, "structured", splits=["test_iid"])["test_iid"]
            nl = evaluate_run(folder, "nl_extracted", str(Path(tmp) / "llm"), ["test_iid"])["test_iid"]
            self.assertEqual(nl["track"], "nl_extracted")
            self.assertTrue((folder / "eval-nl_extracted" / "test_iid" / "metrics.json").exists())
            self.assertEqual(structured["candidates"]["recall"], 1.0)
            self.assertLess(nl["candidates"]["recall"], 1.0)   # the broken transcriptions lost gold versions


if __name__ == "__main__":
    unittest.main()

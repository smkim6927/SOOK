"""SOOK-JTD: deterministic generation, independent checking, level features, controlled sweeps,
interaction-order control, held-out compositions, counterfactual flags, text read-back, the
release validator, metrics and baselines."""
from collections import Counter
import copy
import importlib.util
import json
from pathlib import Path
import unittest

from baselines.jtd_baselines import METHODS, predict
from benchmarks.joint_dependency.checker import Disagreement, check
from benchmarks.joint_dependency.generator import (HELDOUT_PAIRS, LEVELS, STRUCTURAL, SWEEPS, counterfactual,
                                                   finish, generate_split, generate_sweep, unseen)
from benchmarks.joint_dependency.render import BOOKS, LANGS, parse, readback, render
from benchmarks.joint_dependency.resolver import derive, resolve
from evaluation import calibration_metrics as cal
from evaluation.joint_metrics import by_factor, cluster_bootstrap, consistency, score, score_all, summarize

_spec = importlib.util.spec_from_file_location("validate_jtd", Path(__file__).resolve().parents[1] / "scripts/validate_jtd.py")
validate_jtd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(validate_jtd)


def hand_case():
    """Two rules: R1 (score threshold) by filing date, R2 (rate) by approval date, with an exemption
    on R2.v2 referencing R1. Filing 2023-03-01 picks R1.v2 (70 points); the score is 75, so R1 is
    met, the exemption fires and R2 falls back from v2 (40%) to v1 (60%)."""
    data = {
        "facts": {"score": 75, "base": 1000},
        "events": [{"id": "E1", "type": "filed", "date": "2023-03-01", "recorded": "2023-03-02"},
                   {"id": "E2", "type": "approved", "date": "2023-06-01", "recorded": "2023-06-02"},
                   {"id": "E3", "type": "audited", "date": "2023-04-01", "recorded": "2023-04-02"}],
        "rules": [
            {"id": "R1", "kind": "gate", "fact": "score", "anchor": "E1", "lenity": None, "versions": [
                {"id": "R1.v1", "promulgated": "2020-01-01", "effective_from": "2020-01-01", "value": 80, "clause": None},
                {"id": "R1.v2", "promulgated": "2022-12-01", "effective_from": "2023-01-01", "value": 70, "clause": None},
                {"id": "R1.v3", "promulgated": "2023-04-01", "effective_from": "2023-05-01", "value": 78, "clause": None}]},
            {"id": "R2", "kind": "rate", "fact": None, "anchor": "E2", "lenity": None, "versions": [
                {"id": "R2.v1", "promulgated": "2020-01-01", "effective_from": "2020-01-01", "value": 60, "clause": None},
                {"id": "R2.v2", "promulgated": "2023-01-01", "effective_from": "2023-02-01", "value": 40,
                 "clause": {"id": "X1", "type": "exemption", "rule": "R1"}}]}],
        "corrections": [],
        "question": {"known_at": None, "rules": ["R1", "R2"], "decisions": ["D1"], "corrections": []},
    }
    return finish({"case_id": "hand", "family_id": "hand", "split": "test", "level": "L5", "variant": "original",
                   "contrast": None, "edit": None, "factors": {"order": 2}, "heldout": [], "input": data})


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = list(generate_split("train", 48, seed=5))
        cls.heldout = list(generate_split("test_heldout", 24, seed=5))

    def test_deterministic_per_seed(self):
        again = list(generate_split("train", 48, seed=5))
        self.assertEqual(json.dumps(self.train), json.dumps(again))
        other = list(generate_split("train", 48, seed=6))
        self.assertNotEqual(json.dumps(self.train), json.dumps(other))

    def test_checker_agrees_and_catches_tampering(self):
        for case in self.train + self.heldout:
            check(case)
        for field, change in (("versions", lambda g: g["versions"].update(R1="R1.v1" if g["versions"]["R1"] != "R1.v1"
                                                                           else "R1.v2")),
                              ("decisions", lambda g: g["decisions"]["D1"].update(amount=-1))):
            bad = copy.deepcopy(self.train[0])
            change(bad["gold"])
            with self.assertRaises(Disagreement, msg=field):
                check(bad)

    def test_each_level_exercises_its_feature(self):
        originals = [c for c in self.train if c["variant"] == "original"]
        by_level = {lv: [c for c in originals if c["level"] == lv] for lv in LEVELS}
        self.assertTrue(all(by_level.values()))
        newest = lambda c: c["input"]["rules"][0]["versions"][-1]["id"]  # noqa: E731
        self.assertTrue(any(c["gold"]["versions"]["R1"] != newest(c) for c in by_level["L1"]))
        for c in by_level["L2"]:
            self.assertIsNotNone(c["input"]["question"]["known_at"])
        self.assertTrue(any(resolve(c["input"], None)["versions"] != c["gold"]["versions"] for c in by_level["L2"]))
        for c in by_level["L3"]:
            self.assertGreater(len({r["anchor"] for r in c["input"]["rules"]}), 1)
        self.assertTrue(any(c["gold"]["fired"] for c in by_level["L4"]))
        for c in by_level["L5"] + by_level["L6"]:
            self.assertGreaterEqual(c["factors"]["depth"], 1)
        for c in by_level["L6"]:
            self.assertTrue(any(o.startswith("D") for s in c["gold"]["propagation"].values() for o in s))
        for c in by_level["L1"] + by_level["L2"] + by_level["L3"]:
            self.assertEqual(c["factors"]["exceptions"], 0)

    def test_controlled_sweeps_change_only_their_factor(self):
        for factor, (_, values) in SWEEPS.items():
            cases = list(generate_sweep(factor, 3, seed=5))
            self.assertEqual(sorted({c["factors"]["missing_rate" if factor == "missing" else factor] for c in cases}),
                             sorted(values))
            for other in STRUCTURAL:
                if other == factor or (factor == "missing" and other == "missing"):
                    continue
                self.assertEqual(len({str(c["factors"][other]) for c in cases}), 1, f"{factor} moves {other}")

    def test_order_sweep_balances_the_compound_clause(self):
        cases = list(generate_sweep("order", 4, seed=5))
        status = Counter((c["factors"]["order"], c["factors"]["compound"]) for c in cases)
        self.assertEqual(status, Counter({(k, s): 2 for k in (2, 3, 4, 5) for s in ("fires", "near_miss")}))
        heldout = [c for c in self.heldout if c["factors"]["order"] >= 3 and c["variant"] == "original"]
        self.assertTrue(all(c["factors"]["compound"] in ("fires", "near_miss") for c in heldout))
        rows = {m: score_all(cases, {c["case_id"]: predict(c, m) for c in cases}) for m in ("independent", "first_event")}
        for row in rows["independent"]:  # clause-blind: wrong exactly when the clause fires, at every k
            self.assertEqual(row["joint"], row["factors"]["compound"] == "near_miss")
        for row in rows["first_event"]:  # misses only near misses whose late event is not listed first
            if row["factors"]["order"] == 2 or row["factors"]["compound"] == "fires":
                self.assertTrue(row["joint"])

    def test_validator_passes_releases_and_flags_tampering(self):
        cases = self.train[:12] + self.heldout + list(generate_sweep("order", 2, seed=5))
        for case in cases:
            self.assertEqual(validate_jtd.validate(case)[0], [], case["case_id"])
        near = next(c for c in cases if c["factors"]["compound"] == "near_miss")
        for kind, change in (("compound", lambda c: c["factors"].update(compound="fires")),
                             ("factors", lambda c: c["factors"].update(order=c["factors"]["order"] + 1)),
                             ("labels", lambda c: c["gold"]["decisions"]["D1"].update(amount=-1)),
                             ("text", lambda c: c["nl"].update(en=c["nl"]["en"].replace("R1.v1", "R1.v9", 1)))):
            bad = copy.deepcopy(near)
            change(bad)
            self.assertIn(kind, {k for k, _ in validate_jtd.validate(bad)[0]}, kind)

    def test_heldout_split_has_unseen_compositions(self):
        pairs = {f"{k}:{t}" for k, t in HELDOUT_PAIRS}
        for c in self.train:
            self.assertLessEqual(c["factors"]["order"], 2)
            self.assertLessEqual(c["factors"]["depth"], 2)
            self.assertFalse(pairs & set(c["factors"]["pairings"]))
            self.assertEqual(c["heldout"], [])
        for c in self.heldout:
            self.assertTrue(c["factors"]["order"] >= 3 or pairs & set(c["factors"]["pairings"]))
        self.assertTrue(any(c["factors"]["order"] >= 3 for c in self.heldout))
        self.assertTrue(any(pairs & set(c["factors"]["pairings"]) for c in self.heldout))
        self.assertEqual(unseen(self.heldout[0])["nl"]["book"], "unseen")

    def test_text_reads_back_and_rejects_corruption(self):
        case = next(c for c in self.train if c["level"] == "L6")
        for book in BOOKS:
            readback(case["input"], book)
            for lang in LANGS:
                text = render(case["input"], lang, book)
                self.assertEqual(parse(text, lang, book), case["input"])
                other = "unseen" if book == "seen" else "seen"
                with self.assertRaises(ValueError):
                    parse(text, lang, other)
                with self.assertRaises((ValueError, KeyError)):
                    parse(text.replace("R1.v1", "R1.v1x", 1) + "\nstray line", lang, book)

    def test_oracle_is_perfect_and_heuristics_break_where_expected(self):
        cases = self.train + self.heldout
        rows = {m: score_all(cases, {c["case_id"]: predict(c, m) for c in cases}) for m in METHODS}
        oracle = summarize(rows["oracle"])
        self.assertEqual(oracle["joint"]["rate"], 1.0)
        self.assertEqual(oracle["tcvr"]["hits"], 0)
        self.assertEqual(oracle["propagation_exact"]["rate"], 1.0)
        level = {m: by_factor(r, "level") for m, r in rows.items()}
        self.assertEqual(level["independent"]["L1"]["rate"], 1.0)
        self.assertLess(level["independent"]["L4"]["rate"], 1.0)
        self.assertLess(level["as_of_now"]["L2"]["rate"], 1.0)
        self.assertEqual(level["as_of_now"]["L3"]["rate"], 1.0)
        self.assertLess(level["stale"]["L6"]["rate"], 1.0)
        self.assertLess(level["single_anchor"]["L3"]["rate"], 1.0)


class HandCaseTests(unittest.TestCase):
    def test_gold_of_the_hand_case(self):
        gold = hand_case()["gold"]
        self.assertEqual(gold["versions"], {"R1": "R1.v2", "R2": "R2.v1"})
        self.assertEqual(gold["fired"], ["X1"])
        self.assertEqual(gold["decisions"], {"D1": {"label": "grant", "amount": 600}})

    def test_counterfactual_flags(self):
        case = hand_case()
        # Moving the filing into R1.v1's interval raises the threshold to 80: R1 fails, so the
        # exemption no longer fires (R2 -> v2) and the grant is rejected.
        twin = copy.deepcopy(case["input"])
        twin["events"][0]["date"] = "2022-11-01"
        gold = derive(twin)
        self.assertEqual(gold["versions"], {"R1": "R1.v1", "R2": "R2.v2"})
        self.assertEqual(gold["decisions"]["D1"]["label"], "reject")
        made = counterfactual(case, __import__("random").Random(0), want_change=True)
        changed = made["edit"]["must_change"]
        self.assertTrue(changed)
        self.assertEqual(sorted(changed + made["edit"]["must_stay"]), ["D1", "R1", "R2"])
        before = {**case["gold"]["versions"], **case["gold"]["decisions"]}
        after = {**made["gold"]["versions"], **made["gold"]["decisions"]}
        self.assertEqual(changed, sorted(k for k in before if before[k] != after[k]))
        stay = counterfactual(case, __import__("random").Random(0), want_change=False)
        self.assertEqual(stay["edit"]["must_change"], [])
        self.assertEqual(stay["gold"]["versions"], case["gold"]["versions"])
        missing = copy.deepcopy(case["input"])
        missing["events"][0]["date"] = None
        gold = derive(missing)
        self.assertEqual(gold["versions"], {"R1": "insufficient", "R2": "insufficient"})
        self.assertEqual(gold["decisions"]["D1"], {"label": "insufficient", "amount": None})


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.case = hand_case()
        self.gold = {"anchors": self.case["gold"]["anchors"], "versions": {"R1": "R1.v2", "R2": "R2.v1"},
                     "decisions": {"D1": {"label": "grant", "amount": 600}}, "propagation": {},
                     "evidence": self.case["gold"]["evidence"], "confidence": 1.0}

    def test_jva_is_stricter_than_per_rule_accuracy(self):
        half = {**self.gold, "versions": {"R1": "R1.v2", "R2": "R2.v2"}}
        rows = [score(self.case, self.gold), score(self.case, half)]
        s = summarize(rows)
        self.assertEqual(s["version_accuracy"]["rate"], 0.75)  # 2 of 2 rules, then 1 of 2
        self.assertEqual(s["jva"]["rate"], 0.5)
        self.assertEqual(s["joint"]["rate"], 0.5)
        # Ignoring the dependency violates the dependency constraint and, with the gold decision,
        # the decision constraint (40% of 1000 is 400, not 600).
        broken = rows[1]["constraints"]
        self.assertEqual(broken["dependency"], [1, 1])
        self.assertEqual(broken["decision"], [1, 1])
        self.assertEqual(sum(v[0] for v in rows[0]["constraints"].values()), 0)

    def test_propagation_and_evidence_f1(self):
        case = copy.deepcopy(self.case)
        case["gold"]["propagation"] = {"C1": ["R1", "D1"], "C2": []}
        pred = {**self.gold, "propagation": {"C1": ["R1", "R2"], "C2": []}, "evidence": ["E1"]}
        s = summarize([score(case, pred)])
        self.assertEqual((s["propagation"]["tp"], s["propagation"]["fp"], s["propagation"]["fn"]), (1, 1, 1))
        self.assertAlmostEqual(s["propagation"]["f1"], 0.5)
        self.assertEqual(s["propagation_exact"]["rate"], 0.5)
        need = len(case["gold"]["evidence"])
        self.assertAlmostEqual(s["evidence"]["precision"], 1.0)
        self.assertAlmostEqual(s["evidence"]["recall"], 1 / need)

    def test_tcc_counts_pairs_where_both_are_right(self):
        rows = [{"case_id": "a", "variant": "original", "contrast": "a~cf", "joint": True},
                {"case_id": "a~cf", "variant": "counterfactual", "contrast": "a", "joint": True,
                 "edit": {"must_change": ["D1"]}},
                {"case_id": "b", "variant": "original", "contrast": "b~cf", "joint": False},
                {"case_id": "b~cf", "variant": "counterfactual", "contrast": "b", "joint": True,
                 "edit": {"must_change": []}}]
        t = consistency(rows)
        self.assertEqual((t["tcc_change"]["rate"], t["tcc_no_change"]["rate"], t["tcc"]["rate"]), (1.0, 0.0, 0.5))

    def test_calibration_values(self):
        conf, ok = [0.9, 0.9, 0.6, 0.2], [True, False, True, False]
        self.assertAlmostEqual(cal.brier(conf, ok), (0.01 + 0.81 + 0.16 + 0.04) / 4)
        # bins of width 0.1: {0.9: acc .5, conf .9}, {0.6: 1 vs .6}, {0.2: 0 vs .2}
        self.assertAlmostEqual(cal.ece(conf, ok), 0.5 * 0.4 + 0.25 * 0.4 + 0.25 * 0.2)
        # tied pair covered together: risk 1/2 for both, then 1/3, then 2/4
        self.assertAlmostEqual(cal.aurc(conf, ok), (0.5 + 0.5 + 1 / 3 + 0.5) / 4)
        self.assertAlmostEqual(cal.aurc([1.0, 0.5], [True, False]), (0 + 0.5) / 2)
        self.assertEqual(cal.ece([1.0], [True]), 0.0)

    def test_cluster_bootstrap_is_seeded(self):
        rows = [{"family_id": f"f{i % 5}", "joint": i % 5 < 2 or i == 7} for i in range(30)]
        stat = lambda rs: sum(r["joint"] for r in rs) / len(rs)  # noqa: E731
        first = cluster_bootstrap(rows, stat, draws=200, seed=1)
        self.assertEqual(first, cluster_bootstrap(rows, stat, draws=200, seed=1))
        self.assertLess(first[0], stat(rows) + 1e-9)
        self.assertGreater(first[1], stat(rows) - 1e-9)
        self.assertLess(first[0], first[1])
        # a statistic undefined on every resample (e.g. no family of the kind it needs) has no interval
        self.assertIsNone(cluster_bootstrap(rows, lambda rs: None, draws=50))


if __name__ == "__main__":
    unittest.main()

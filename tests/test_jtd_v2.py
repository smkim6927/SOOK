"""SOOK-JTD release v2: clause operators (resolver and checker agree with a brute-force reading),
the neutral phrasebook, held-out axes, calibration split isolation, operator x status balance,
interaction degree, and that release v1 is unchanged."""
from collections import Counter
import copy
import hashlib
import importlib.util
from itertools import product
import json
from pathlib import Path
import unittest

from benchmarks.joint_dependency import checker, logic
from benchmarks.joint_dependency.generator import HELDOUT_PAIRS, generate_split, generate_sweep
from benchmarks.joint_dependency.render import parse, readback
from benchmarks.joint_dependency.resolver import clause_truth

_spec = importlib.util.spec_from_file_location("validate_jtd", Path(__file__).resolve().parents[1] / "scripts/validate_jtd.py")
validate_jtd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(validate_jtd)

# sha256 of generator output for a few v1 cases (seed 911) at the release that build_jtd.py writes
# to data/processed/jtd; any change to v1 generation shows here
V1_GOLDEN = "d17ac6b98437c57fa70e4066b3dd0dc7a6143916a702f2aec3d76fa3f7b31cbd"
# sha256 of manifest.json of a small release-1 build (6 cases per split, 2 per sweep value)
V1_MANIFEST = "610e2a6d0ad96baeacf3022816d5d7c2169a6078d11689a8963c8c9f9c1157d2"


def brute(op, need, known):
    """Truth by enumerating every filling of the unknown predicates."""
    test = {"all": lambda t, m: t == m, "any": lambda t, m: t > 0, "none": lambda t, m: t == 0,
            "at_least": lambda t, m: t >= need}[op]
    holes = [i for i, k in enumerate(known) if k is None]
    seen = set()
    for fill in product((False, True), repeat=len(holes)):
        full = list(known)
        for i, v in zip(holes, fill):
            full[i] = v
        seen.add(test(sum(full), len(full)))
    return seen.pop() if len(seen) == 1 else None


class OperatorTests(unittest.TestCase):
    def test_resolver_and_checker_match_brute_force(self):
        for op in ("all", "any", "at_least", "none"):
            for m in range(1, 5):
                for need in (range(2, m) if op == "at_least" else (None,)):
                    for known in product((True, False, None), repeat=m):
                        clause = {"op": op, "min": need}
                        want = brute(op, need, list(known))
                        self.assertEqual(clause_truth(clause, list(known)), want, (op, need, known))
                        self.assertEqual(checker._clause(clause, list(known)), want, (op, need, known))

    def test_v1_clauses_have_no_operator_field_and_v1_is_unchanged(self):
        cases = list(generate_split("test_heldout", 6, seed=911)) + list(generate_sweep("order", 2, seed=911))
        blob = json.dumps(cases, sort_keys=True)
        self.assertEqual(hashlib.sha256(blob.encode()).hexdigest(), V1_GOLDEN)
        self.assertNotIn('"op"', blob)

    def test_release_1_manifest_is_unchanged(self):
        import tempfile
        spec = importlib.util.spec_from_file_location("build_jtd", Path(__file__).resolve().parents[1] / "scripts/build_jtd.py")
        build = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build)
        with tempfile.TemporaryDirectory() as tmp:
            build.main(["--output", tmp, "--train", "6", "--dev", "6", "--test-iid", "6", "--test-heldout", "6",
                        "--sweep", "2"])
            digest = hashlib.sha256((Path(tmp) / "manifest.json").read_bytes()).hexdigest()
        self.assertEqual(digest, V1_MANIFEST)

    def test_neutral_book_reads_back_every_operator_and_old_books_refuse_them(self):
        case = next(c for c in logic.generate_sweep("op", 1, seed=3) if c["factors"]["compound_op"] == "at_least")
        self.assertEqual(case["nl"]["book"], "neutral")
        for lang in ("en", "ko"):
            self.assertEqual(parse(case["nl"][lang], lang, "neutral"), case["input"])
            self.assertNotIn("subsidy", case["nl"][lang])
        with self.assertRaises(ValueError):
            readback(case["input"], "seen")


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = {s: list(logic.generate_split(s, 24, seed=5)) for s in logic.SPLITS}
        cls.sweeps = {f: list(logic.generate_sweep(f, 4, seed=5)) for f in ("op", "order")}

    def originals(self, split):
        return [c for c in self.splits[split] if c["variant"] == "original"]

    def test_families_and_inputs_never_cross_splits(self):
        rows = {s: [(c["case_id"], c["family_id"], c["variant"], c["contrast"],
                     hashlib.sha256(json.dumps(c["input"], sort_keys=True).encode()).hexdigest()) for c in cases]
                for s, cases in self.splits.items()}
        self.assertEqual(validate_jtd.split_integrity(rows), [])
        leaked = copy.deepcopy(rows)
        leaked["calibration"].append(leaked["train"][0])  # a training family reused for calibration
        self.assertTrue(validate_jtd.split_integrity(leaked))
        self.assertTrue(all(c["family_id"].startswith("jtd2-") for cases in self.splits.values() for c in cases))

    def test_heldout_axes_are_absent_in_distribution(self):
        iid = [c for s in ("train", "dev", "test_iid", "calibration") for c in self.splits[s]]
        ops = lambda c: {v["clause"].get("op", "all") for r in c["input"]["rules"] for v in r["versions"]  # noqa: E731
                         if v["clause"] and v["clause"]["type"] == "transitional"} - {"all"}
        anchors = lambda c: {(r["kind"], next(e["type"] for e in c["input"]["events"] if e["id"] == r["anchor"]))  # noqa: E731
                             for r in c["input"]["rules"]}
        years = lambda c: [int(e["date"][:4]) for e in c["input"]["events"] if e["date"]]  # noqa: E731
        for c in iid:
            self.assertLessEqual(len(ops(c)), 1)
            self.assertNotIn("at_least", ops(c))
            self.assertLessEqual(c["factors"]["order"], 4)
            self.assertLessEqual(c["factors"]["depth"], 2)
            self.assertFalse(anchors(c) & set(HELDOUT_PAIRS))
            self.assertLess(min(years(c)), 2030)
        self.assertTrue(all(ops(c) == {"any", "none"} for c in self.splits["test_ood_ops"]))
        self.assertTrue(all(c["factors"]["order"] >= 5 for c in self.splits["test_ood_arity"]))
        self.assertTrue(all(c["factors"]["depth"] == 3 for c in self.splits["test_ood_depth"]))
        self.assertTrue(all(anchors(c) & set(HELDOUT_PAIRS) for c in self.splits["test_ood_roles"]))
        self.assertTrue(all(min(years(c)) >= 2030 for c in self.splits["test_ood_time"]))

    def test_status_is_balanced_per_operator_and_arity(self):
        for factor, cases in self.sweeps.items():
            cells = Counter((c["factors"]["order"], c["factors"]["compound_op"], c["factors"]["compound"]) for c in cases)
            self.assertEqual(set(cells.values()), {2}, factor)  # every (k, op) cell: 2 fires and 2 near misses
            self.assertEqual(len({c["factors"]["distractors"] for c in cases}), 1)
        # the operator cycles every 4 cases of a level (24 cases with six levels): 72 cases cover all three
        train = Counter((c["factors"]["compound_op"], c["factors"]["compound"])
                        for c in logic.generate_split("train", 72, seed=5, twins=False) if c["factors"]["compound"])
        self.assertEqual({op for op, _ in train}, set(logic.IID_OPS))
        self.assertTrue(all(train[op, "fires"] and train[op, "near_miss"] for op in logic.IID_OPS))

    def test_validator_passes_and_degree_matches_clause_size(self):
        for split in ("train", "test_ood_ops", "test_ood_arity", "calibration"):
            for case in self.splits[split]:
                fails, facts = validate_jtd.validate(case)
                self.assertEqual(fails, [], case["case_id"])
                if facts.get("compound"):
                    self.assertEqual(facts["degree"], len(case["factors"]["predicates"]))
        bad = copy.deepcopy(next(c for c in self.sweeps["op"] if c["factors"]["compound_op"] == "none"))
        bad["factors"]["predicates"] = [1 - x for x in bad["factors"]["predicates"]]
        self.assertIn("compound", {k for k, _ in validate_jtd.validate(bad)[0]})


if __name__ == "__main__":
    unittest.main()

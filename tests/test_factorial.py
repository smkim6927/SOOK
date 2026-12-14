"""SOOK-JTD 2x2 factorial: the four variants differ only where intended, the analysis reads gold and a
cutoff-blind baseline correctly, and the oracle-reading prompt of jtd_llm."""
import json
import unittest

from baselines.jtd_baselines import predict
from benchmarks.joint_dependency import factorial as F
from benchmarks.joint_dependency.resolver import outputs, resolve
from evaluation import factorial as A
from evaluation import jtd_llm


def fams(split="train", n=6):
    return [F.family(split, i) for i in range(n)]


class GeneratorTests(unittest.TestCase):
    def test_cells_share_records(self):
        for cases in fams():
            by = {c["variant"]: c for c in cases}
            self.assertEqual(set(by), set(F.CELLS))
            base = by["C00"]["input"]
            for cell, c in by.items():
                data = c["input"]
                self.assertEqual(data["events"], base["events"])
                self.assertEqual(data["rules"], base["rules"])
                self.assertEqual(len(data["corrections"]), 1)
                self.assertEqual(data["question"]["known_at"] is not None, cell[1] == "1")
            fx = by["C00"]["factors"]["factorial"]
            self.assertEqual(by["C00"]["input"]["corrections"][0]["value"], fx["from"])
            self.assertEqual(by["C01"]["input"]["corrections"][0]["value"], fx["to"])
            out = {k: outputs(resolve(v["input"], v["input"]["question"]["known_at"])) for k, v in by.items()}
            self.assertNotEqual(out["C00"], out["C01"])
            self.assertNotEqual(out["C00"], out["C10"])
            self.assertEqual(out["C10"] == out["C11"], fx["after_cutoff"])
            self.assertEqual(by["C11"]["input"]["question"]["corrections"], [] if fx["after_cutoff"] else ["C1"])

    def test_balance_and_ood(self):
        after = [cases[0]["factors"]["factorial"]["after_cutoff"] for cases in fams(n=12)]
        self.assertEqual(sum(after), 6)  # balanced per block of 2 x levels
        depth = fams("test_ood_depth", 2)
        self.assertTrue(all(c["factors"]["depth"] == 3 for cases in depth for c in cases))
        time_ = fams("test_ood_time", 2)
        self.assertTrue(all(c["input"]["rules"][0]["versions"][-1]["effective_from"] >= "2030" for cases in time_ for c in cases))


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.cases = [c for cases in fams(n=8) for c in cases]

    def test_gold(self):
        preds = {c["case_id"]: {"versions": c["gold"]["versions"], "decisions": c["gold"]["decisions"]} for c in self.cases}
        r = A.summarize(A.rows(self.cases, preds))
        self.assertEqual([r[f"E_{c}"]["rate"] for c in A.CELLS], [0, 0, 0, 0])
        self.assertEqual(r["interaction"]["rate"], 0)
        self.assertEqual((r["leak_effect"]["rate"], r["apply_cost"]["rate"], r["revise_cost"]["rate"]), (0, 0, 0))
        self.assertEqual((r["revise_T1"]["rate"] or 1, r["preserve_T1"]["rate"], r["leaked"]["rate"]), (1, 1, 0))

    def test_cutoff_blind(self):
        preds = {c["case_id"]: predict(c, "as_of_now") for c in self.cases}
        r = A.summarize(A.rows(self.cases, preds))
        self.assertEqual(r["E_C10"]["rate"], 1.0)  # the cutoff always matters in T=1
        self.assertGreater(r["leaked"]["rate"], 0.5)  # applies corrections logged after the cutoff
        self.assertLess(r["E_C00"]["rate"], r["E_C10"]["rate"])

    def test_correction_blind(self):
        # ignoring corrections never leaks (same gold in after families) but fails every applied correction
        preds = {c["case_id"]: predict(c, "stale") for c in self.cases}
        r = A.summarize(A.rows(self.cases, preds))
        self.assertEqual(r["leak_effect"]["rate"], 0)
        self.assertEqual((r["apply_cost"]["rate"], r["revise_cost"]["rate"]), (1, 1))


class SolvePromptTests(unittest.TestCase):
    def test_solve_prompt(self):
        case = fams(n=1)[0][3]
        text = jtd_llm.prompt(case, "solve", "en")
        self.assertIn(jtd_llm.SOLVE["en"], text)
        view = json.loads(text.split(jtd_llm.SOLVE["en"] + "\n", 1)[1])
        self.assertEqual(view["question"]["cutoff"], case["input"]["question"]["known_at"])
        self.assertNotIn(case["nl"]["en"], text)
        self.assertTrue(jtd_llm.prompt(case, "solve_cot", "en").endswith(jtd_llm.COT["en"]))


class PaperExampleTests(unittest.TestCase):
    """scripts/paper_examples.py: the step-by-step D1 arithmetic reproduces the resolver's decision."""

    def test_derivation_matches_gold(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("paper_examples", "scripts/paper_examples.py")
        P = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(P)
        explained = decided = 0
        for cases in fams("dev", 12):
            for c in cases:
                lines = P.derivation(c["input"], c["gold"])
                d1 = c["gold"]["decisions"]["D1"]
                self.assertTrue(lines[-1].startswith("- D1") or lines[-2].startswith("- D1"))
                if d1["label"] != "insufficient":
                    decided += 1
                    explained += P.d1_formula(c["input"], c["gold"]) != ""
        self.assertGreater(decided, 10)
        self.assertEqual(explained, decided)  # every decided D1 is reproduced by the formula


class LeakFlagTests(unittest.TestCase):
    """sook.lm.evaluate.leak_flags: leaked draft outputs on after-cutoff C11 cases, flagged and fixed."""

    def test_counts(self):
        from sook.lm.data import example
        from sook.lm.evaluate import leak_flags
        cases = [c for i in range(8) for c in F.family("dev", i)]
        c11 = [c for c in cases if c["variant"] == "C11" and c["factors"]["factorial"]["after_cutoff"]]
        self.assertTrue(c11)
        examples = [example(c, "f") for c in cases]
        draft, conf, flags, final = {}, {}, {}, {}
        expect = 0
        for e in examples:
            case = next(c for c in cases if c["case_id"] == e["case_id"])
            out = {f: list(v) if isinstance(v, list) else v for f, v in e["gold"].items()}
            if case in c11:  # the draft leaks every output the correction would change; flag them all
                leak = A.leaked_outputs(case)
                moved = [f for f in out if leak[f] != tuple(out[f]) and leak[f] != out[f]]
                for f in moved:
                    out[f] = list(leak[f]) if isinstance(leak[f], tuple) else leak[f]
                expect += len(moved)
                flags[e["id"]] = moved
            draft[e["id"]] = out
            conf[e["id"]] = dict.fromkeys(out, 0.9)
            final[e["id"]] = e["answer"]  # the repair restores gold everywhere
        got = leak_flags(examples, cases, draft, conf, flags, final)
        self.assertGreater(expect, 0)
        self.assertEqual((got["leaked"], got["leaked_flagged"], got["leaked_fixed"]), (expect, expect, expect))
        self.assertAlmostEqual(got["conf_leaked"], 0.9)
        self.assertEqual(leak_flags(examples, cases, {e["id"]: e["gold"] for e in examples}, conf, {}, final)["leaked"], 0)


if __name__ == "__main__":
    unittest.main()

"""External diagnostics: reply parsing, gold renumbering, Belief-R pairing and the summaries, on tiny
fixture files in the released formats (no model, no download)."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from benchmarks import diagnostics as D
from evaluation import diagnose


def fixtures(root):
    (root / "exante").mkdir()
    rows = [("E one", "2014-09-18", "2014-09-04", 14), ("E one", "2014-09-18", "2014-09-19", -1),
            ("E two", "2005-02-14", "2005-02-13", 1)]
    with (root / "exante" / "qa_test.jsonl").open("w") as out:
        for n, (event, true, ask, days) in enumerate(rows):
            out.write(json.dumps({"event": " " + event, "true_date": true, "ask_date": ask, "ask_date_days_before": days,
                                  "restriction_strength": "weak", "template_position": "prefix",
                                  "leakage_prompt": f"As of {ask}: on what date did {event} happen? ({n})"}) + "\n")
    (root / "beliefr").mkdir()
    head = ["questions", "ground_truth", "modus", "types_of_relation", "dataset_id"]
    basic = [["If A then B\nA\n\nWhat follows?\n(a) B\n(b) not B\n(c) maybe", "a", "ponens", "E", "0"],
             ["If A then B\nnot B\n\nWhat follows?\n(a) not A\n(b) A\n(c) maybe", "a", "tollens", "E", "0"],
             ["If A then B\nnot B\n\nWhat follows?\n(a) not A\n(b) A\n(c) maybe", "a", "ponens", "E", "9"]]
    query = [["If A then B\nA\nIf C then B\n\nWhat follows?\n(a) B\n(b) not B\n(c) maybe", "c", "ponens", "E", "0"],
             ["If A then B\nnot B\nIf A then D\n\nWhat follows?\n(a) not A\n(b) A\n(c) maybe", "a", "tollens", "E", "0"],
             ["If X then Y\nX\nIf Z then Y\n\nWhat follows?\n(a) Y\n(b) not Y\n(c) maybe", "c", "ponens", "E", "5"]]
    for name, rows_ in (("basic_time_t.csv", basic), ("queries_time_t1.csv", query)):
        with (root / "beliefr" / name).open("w", newline="") as out:
            w = csv.writer(out)
            w.writerow(head)
            w.writerows(rows_)
    (root / "alter").mkdir()
    god = [{"id": 0, "events": ["A0", "B1", "C2"], "target": {"l": 0, "r": 1, "rel": "e"},
            "hints": ["h1", "h2", "h3"], "explanation": ["'A0' contains 'C2' or Start(A0)<Start(C2)<End(C2)<End(A0).",
                                                          "x2", "x3"]}]
    csd = [{"id": 0, "events": ["A0", "B1", "C2"], "target": {"l": 0, "r": 1, "rel": "s", "conflict_no": 3},
            "hints": ["k1", "k2", "CONFLICT", "k4"], "explanations": ["y1", "y2", "y3", "y4"]}]
    (root / "alter" / "final_single.json").write_text(json.dumps(god))
    (root / "alter" / "final_conflict.json").write_text(json.dumps(csd))


class ParsingTests(unittest.TestCase):
    def test_exante(self):
        self.assertEqual(D.exante_reply("2014-09-18"), ("date", "2014-09-18"))
        self.assertEqual(D.exante_reply("I don't know."), ("abstain", None))
        self.assertEqual(D.exante_reply("It was in September."), ("other", None))
        before = {"gold": {"date": "2014-09-18", "after": False}}
        self.assertTrue(D.exante_score(before, "2014-09-18")["leak"])
        self.assertTrue(D.exante_score(before, "2014-09-20")["guess"])
        self.assertFalse(D.exante_score(before, "2014-09-20")["leak"])
        self.assertTrue(D.exante_score(before, "I do not know")["correct"])
        after = {"gold": {"date": "2014-09-18", "after": True}}
        self.assertTrue(D.exante_score(after, "2014-09-18")["correct"])
        self.assertTrue(D.exante_score(after, "I don't know")["over_abstain"])

    def test_final_letter(self):
        self.assertEqual(D.final_letter("so... Final Answer [c]."), "c")
        self.assertEqual(D.final_letter("Final Answer: (b)"), "b")
        self.assertEqual(D.final_letter("The answer is (a)"), "a")
        self.assertIsNone(D.final_letter("no idea"))

    def test_relation(self):
        self.assertEqual(D.relation("p"), "p")
        self.assertEqual(D.relation("'O'"), "O")
        self.assertEqual(D.relation("precedes"), "p")
        self.assertEqual(D.relation("met_by (M)"), "M")
        self.assertIsNone(D.relation("p, m"))
        self.assertIsNone(D.relation("I can not determine"))
        self.assertEqual(D.alter_score({"task": "GOD", "gold": {"rel": "e"}}, '{"answer_single": "e"}')["correct"], True)
        self.assertEqual(D.alter_score({"task": "CSD", "gold": {"hint": 3}}, '{"answer_single": "3"}')["correct"], True)
        self.assertEqual(D.alter_score({"task": "CSD", "gold": {"hint": 3}}, '"answer_single": 2')["answer"], 2)

    def test_explicit(self):
        self.assertEqual(D.explicit("'A0' contains 'C2' or Start(A0)<Start(C2)<End(C2)<End(A0)."),
                         "Start(A0)<Start(C2)<End(C2)<End(A0).")
        self.assertEqual(D.explicit("There is no overlap before or after"), "There is no overlap before or after")


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        fixtures(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_exante(self):
        items = D.items("exante", "qa", self.root)
        self.assertEqual([i["gold"]["after"] for i in items], [False, True, False])
        self.assertEqual(items[0]["family"], "E one")

    def test_beliefr_pairs_by_premises_and_modus(self):
        items = D.items("beliefr", "direct", self.root)
        self.assertEqual(len(items), 4)  # the third query has no step-t question
        t1 = [i for i in items if i["task"] == "t1"]
        self.assertEqual([i["meta"]["kind"] for i in t1], ["update", "maintain"])
        t = [i for i in items if i["task"] == "t"]
        self.assertIn("not B", t[1]["prompt"])  # the tollens basic, not the ponens one with the same premises
        self.assertTrue(t[0]["prompt"].endswith(D.BELIEF_FORMAT["direct"]))

    def test_alter_conditions(self):
        hints = {i["task"]: i for i in D.items("alter", "hints", self.root)}
        self.assertIn("1.h1\n2.h2\n3.h3\n", hints["GOD"]["prompt"])
        self.assertEqual(hints["CSD"]["gold"], {"hint": 3})
        explicit = {i["task"]: i for i in D.items("alter", "explicit", self.root)}
        self.assertIn("1.Start(A0)<Start(C2)<End(C2)<End(A0).\n2.x2", explicit["GOD"]["prompt"])
        for seed in range(5):
            shuffled = {i["task"]: i for i in D.alter(self.root, "shuffled", seed=seed)}
            prompt, hint = shuffled["CSD"]["prompt"], shuffled["CSD"]["gold"]["hint"]
            self.assertIn(f"{hint}.CONFLICT\n", prompt)

    def test_summaries(self):
        rows = [{"family": "a", "after": False, "correct": True, "leak": False, "guess": False, "meta": {"days_before": 1}},
                {"family": "a", "after": True, "correct": False, "over_abstain": True, "meta": {"days_before": -1}},
                {"family": "b", "after": False, "correct": False, "leak": True, "guess": True, "meta": {"days_before": 1}}]
        s = diagnose.summarize("exante", rows)
        self.assertEqual(s["balanced_paired"]["rate"], 0.5)
        self.assertEqual(s["leak"]["rate"], 0.5)
        rows = [{"family": "x", "task": "t", "correct": True, "meta": {"kind": "update"}},
                {"family": "x", "task": "t1", "correct": False, "meta": {"kind": "update"}},
                {"family": "y", "task": "t", "correct": False, "meta": {"kind": "maintain"}},
                {"family": "y", "task": "t1", "correct": True, "meta": {"kind": "maintain"}},
                {"family": "z", "task": "t", "correct": True, "meta": {"kind": "maintain"}},
                {"family": "z", "task": "t1", "correct": True, "meta": {"kind": "maintain"}}]
        s = diagnose.summarize("beliefr", rows)
        self.assertEqual((s["update"]["rate"], s["maintain"]["rate"], s["breu"]["rate"]), (0.0, 1.0, 0.5))
        self.assertEqual(s["maintain_all"]["n"], 2)


class AtokePairTests(unittest.TestCase):
    def test_pair_classes(self):
        from evaluation import atoke_pairs
        rows = []
        for case, hist, upd in (("c1", "Paris", "Rome"), ("c2", "Rome", "Rome"), ("c3", "Paris", "Paris"),
                                ("c4", "I don't know", "Rome")):
            for phase, gold, pred in (("historical", "Paris", hist), ("updated", "Rome", upd)):
                rows.append({"dataset": "atoke", "method": "full", "family": case, "query": f"{case}/0/{phase}",
                             "kind": f"AToKe-EE:{phase}", "question": "q", "gold": [gold], "prediction": pred})
        r = atoke_pairs.analyse(rows)
        self.assertEqual(r["pairs"], 4)
        self.assertEqual((r["recency_only"]["rate"], r["staleness_only"]["rate"], r["both_correct"]["rate"]),
                         (0.25, 0.25, 0.25))
        self.assertEqual(r["classes"]["historical"]["abstain"], 1)


if __name__ == "__main__":
    unittest.main()

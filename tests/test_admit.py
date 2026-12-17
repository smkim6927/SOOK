"""Admissibility scoring (sook.lm.admit): items, metrics, the four losses on the tiny encoder, and the hand-over
of its lists to scope-then-answer."""
import importlib.util
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from sook.lm import admit as A
from sook.lm import real as R

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_real_probes", ROOT / "scripts" / "build_real_probes.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

try:
    import torch  # noqa: F401
except ImportError:  # the pure-Python parts are still tested
    torch = None


def families(n, seed=0):
    """Statute families with three versions; the cutoff falls before or after the newest one."""
    rng, out = Random(seed), []
    for k in range(n):
        y = sorted(rng.sample(range(1970, 2015), 3))
        recs = [{"id": f"v{i + 1}", "version_id": f"a@{i}", "promulgated": f"{yy}-03-01", "effective": f"{yy}-06-01",
                 "text": f"text {k}\nsecond line"} for i, yy in enumerate(y)]
        cutoff = f"{y[2] - 1}-12-31" if k % 2 else f"{y[2] + 1}-01-01"
        full = {"family_id": f"f{k}", "law": "법", "article": f"법 제{k}조", "article_key": str(k), "target": "2020-01-01",
                "cutoff": cutoff, "records": recs}
        out.append(P.family(full, ["v3"], f"f{k}", {}))
    return out


def write_real(folder, fams, split="test"):
    (folder / "statute").mkdir(parents=True, exist_ok=True)
    (folder / "statute" / f"{split}.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for f in fams for c in f))


class ItemTests(unittest.TestCase):
    def test_item(self):
        after = families(2)[1][3]
        it = A.item("x", after)
        self.assertEqual([(r["usable"], r["applies"]) for r in it["records"]], [(1, 0), (1, 1), (0, 0)])
        self.assertTrue(it["records"][0]["gap"] < it["records"][1]["gap"] < 0 < it["records"][2]["gap"] < 1)
        self.assertEqual(it["records"][0]["text"], f"v1: 공포 {after['records'][0]['promulgated']}, 시행 "
                                                    f"{after['records'][0]['effective']}: text 1\nsecond line")
        self.assertTrue(it["query"].endswith("까지 공포된 기록만 사용한다.") and "v1:" not in it["query"])

    def test_stay_query_moves_the_cutoff_between_the_same_records(self):
        after = families(2)[1][3]
        dates = [r["promulgated"] for r in after["records"]]
        for seed in range(10):
            q = A.stay_query(after, Random(seed))
            moved = q.split("\n")[-1][:10]
            self.assertTrue(dates[1] <= moved < dates[2] and moved != after["cutoff"], moved)
        self.assertIsNone(A.stay_query(dict(after, task="facts", late_records=[]), Random(0)))

    def test_trim_keeps_the_excluded_record_and_the_one_that_applies(self):
        it = A.item("x", families(2)[1][3])
        for seed in range(5):
            self.assertEqual([r["id"] for r in A.trim(it, 2, Random(seed))["records"]], ["v2", "v3"])
        self.assertIs(A.trim(it, 0, Random(0)), it)
        self.assertIs(A.trim(it, 3, Random(0)), it)

    def test_metrics(self):
        self.assertEqual(A.auroc([3, 2], [1, 0]), 1.0)
        self.assertEqual(A.auroc([1, 0], [3, 2]), 0.0)
        self.assertEqual(A.auroc([1, 1], [1, 1]), 0.5)
        self.assertIsNone(A.auroc([1], []))
        rows = [{"usable": 1, "gap": -30.0}, {"usable": 1, "gap": -1.0}, {"usable": 0, "gap": 0.5}, {"usable": 0, "gap": 9.0}]
        self.assertTrue(A.boundary_pair(rows, [0.9, 0.1, 0.5, 0.0]))  # the far usable record over the near excluded one
        self.assertFalse(A.boundary_pair(rows, [0.2, 0.9, 0.5, 0.0]))  # a score that follows closeness fails it
        self.assertIsNone(A.boundary_pair(rows[:2], [0.1, 0.2]))
        items = [A.item(str(i), f[3]) for i, f in enumerate(families(6))]
        right = [[1.0 if r["usable"] else -1.0 for r in it["records"]] for it in items]
        t = A.best_threshold(items, right)
        m = A.summarize(items, right, t)
        self.assertEqual((m["exact"], m["precision"], m["recall"], m["auroc"], m["boundary_pair"]), (1.0, 1.0, 1.0, 1.0, 1.0))
        self.assertEqual([A.late_list(it, sc, t) for it, sc in zip(items, right)][1], ["v3"])
        near = [[-abs(r["gap"]) for r in it["records"]] for it in items]  # relevance: closer to the limit is better
        self.assertEqual(A.summarize(items, near)["boundary_pair"], 0.0)


@unittest.skipIf(torch is None, "torch is not installed")
class TrainTests(unittest.TestCase):
    def run_loss(self, loss, kind):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_real(tmp / "real", families(12, 1), "train")
            write_real(tmp / "real", families(6, 2), "dev")
            write_real(tmp / "real", families(6, 3), "test")
            common = ["--encoder", "tiny", "--kind", kind, "--real", str(tmp / "real"), "--batch", "4", "--seed", "5"]
            log = A.main(["train", *common, "--loss", loss, "--train", "rs-train", "--dev", "rs-dev", "--epochs", "3",
                          "--lr", "3e-3", "--warmup", "1", "--output", str(tmp / "run")])
            report = A.main(["eval", *common, "--scorer", str(tmp / "run"), "--splits", "rs-test", "--output", str(tmp / "eval")])
            scope = [json.loads(x) for x in (tmp / "eval" / "scope-rs-test.jsonl").read_text().splitlines()]
            cases = R.load_inputs("rs-test", tmp / "real")
            self.assertEqual({r["id"] for r in scope}, {i for i, c in cases.items() if c["cutoff"] is not None})
            self.assertTrue(all(set(r["late"]) <= {x["id"] for x in cases[r["id"]]["records"]} for r in scope))
            self.assertIn("rs-test", A.table([tmp / "eval"]))
            return log, report["splits"]["rs-test"], json.loads((tmp / "run" / "config.json").read_text())

    def test_every_loss_trains_and_hands_over_lists(self):
        for loss, kind in (("bce", "bi"), ("bce", "cross"), ("trpo", "bi"), ("bce+pref", "cross"), ("bce+cons", "bi")):
            log, m, config = self.run_loss(loss, kind)
            self.assertEqual(len(log), 3, loss)
            self.assertTrue(all(row["loss"] == row["loss"] and row["loss"] < 50 for row in log), (loss, log))  # finite
            self.assertLess(log[-1]["loss"], log[0]["loss"], (loss, kind))
            self.assertEqual((m["cases"], m["records"], config["loss"], config["kind"]), (12, 30, loss, kind))
            self.assertIsNotNone(m["exact"])
        log, _, _ = self.run_loss("bce+cons", "bi")
        self.assertIn("cons", log[0])

    def test_frozen_encoder_needs_no_scorer(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_real(tmp / "real", families(6, 3), "test")
            report = A.main(["eval", "--encoder", "tiny", "--real", str(tmp / "real"), "--splits", "rs-test", "--output", str(tmp / "e")])
            m = report["splits"]["rs-test"]
            self.assertIsNone(report["threshold"])
            self.assertTrue(0 <= m["auroc"] <= 1 and "exact" not in m and not (tmp / "e" / "scope-rs-test.jsonl").exists())


if __name__ == "__main__":
    unittest.main()

"""Paired family bootstrap (scripts/paired_bootstrap.py): its point values are those of metrics.json, and a
method that leaks differs from one that does not."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("paired_bootstrap", ROOT / "scripts" / "paired_bootstrap.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

from sook.lm import evaluate as E  # noqa: E402
from sook.lm import real as R  # noqa: E402
from sook.lm import view as V  # noqa: E402

DATA, REAL = ROOT / "data/processed/lm-real", ROOT / "data/processed/real"


def scripted(folder, split, leak, limit=40):
    """An answer-mode run whose replies are the gold, or in leak cells the answer the late records give."""
    inputs, book = V.load_inputs(split, real=REAL), {}
    for e in E.read(DATA / f"{split}.jsonl"):
        value = {**e["gold"], **(R.leak_values(inputs[e["id"]]) if leak else {})}
        book[e["prompt"]] = json.dumps({"versions": value, "decisions": {}})
    args = SimpleNamespace(output=folder, mode="answer", adapter=None, tau=[0.5], tag="t", model="m", revision=None,
                           backend="auto", max_model_len=8192, api_extra=None, splits=[split], data=DATA, limit=limit,
                           max_new_tokens=64, v2=folder, factorial=folder, real=REAL, keep_cutoff=None, scope_file=None)
    E.run(args, lambda prompts, n, bar=None: [book[p] for p in prompts])
    return json.loads((folder / split / "metrics.json").read_text())


@unittest.skipUnless((DATA / "rs-test.jsonl").exists(), "no SOOK-Real lm files here")
class PairedBootstrapTests(unittest.TestCase):
    def test_point_values_match_metrics_and_the_leak_shows(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            right, leak = scripted(tmp / "right", "rs-test", False), scripted(tmp / "leak", "rs-test", True)
            a = B.family_rows(tmp / "leak", "rs-test", DATA)
            b = B.family_rows(tmp / "right", "rs-test", DATA)
            res = B.compare([a], [b], draws=300)
            m, fac = res["metrics"], leak["factorial"]
            self.assertEqual(res["families"], fac["families"])
            self.assertAlmostEqual(m["joint"]["a"], leak["joint"])
            for k in ("leak_effect", "apply_cost", "revise_cost", "interaction", "E_C11"):
                self.assertAlmostEqual(m[k]["a"], fac[k]["rate"], msg=k)
            self.assertAlmostEqual(m["leaked"]["a"], fac["leaked"]["rate"])
            self.assertEqual((m["leaked"]["a"], m["leaked"]["b"]), (1.0, 0.0))  # every leakable output leaks in A
            rows = B.family_rows(tmp / "leak", "rs-test", DATA)
            share = sum(all(v[0]) for v in rows.values()) / len(rows)
            self.assertAlmostEqual(m["all4"]["a"], share)  # families with all four cells right
            self.assertEqual(m["all4"]["b"], 1.0)
            self.assertEqual(B.point([a])["leaked"], 1.0)
            self.assertAlmostEqual(m["joint"]["b"], right["joint"])
            self.assertEqual(m["leak_effect"]["b"], 0.0)
            self.assertGreater(m["leak_effect"]["diff_ci"][0], 0)  # every after family leaks in A
            self.assertLess(m["leak_effect"]["p"], 0.01)
            self.assertEqual(m["apply_cost"]["diff"], 0.0)  # before families are right in both
            # two seeds of one method: the mean of the two, and the seeds are resampled, so the interval spans
            # the two seed values (0 and 1) far more than the family resampling alone would
            two = B.compare([a, b], draws=400)["metrics"]["leak_effect"]
            self.assertAlmostEqual(two["a"], m["leak_effect"]["a"] / 2)
            self.assertEqual(two["a_seeds"], [m["leak_effect"]["a"], 0.0])
            self.assertLess(two["a_ci"][0], 0.1)
            self.assertGreater(two["a_ci"][1], 0.9)
            self.assertIn("leak_effect", B.table(B.compare([a], [b], draws=100)))
            self.assertEqual(B.default_data("rs-cross").name, "lm-real-probes")
            self.assertEqual(B.default_data("ms-test").name, "lm-real-v3")


if __name__ == "__main__":
    unittest.main()

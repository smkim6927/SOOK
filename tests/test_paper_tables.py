"""Paper tables (scripts/paper_tables.py) from scripted evaluation folders."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = load("paper_tables")
from tests.test_paired_bootstrap import DATA, scripted  # noqa: E402


@unittest.skipUnless((DATA / "rs-test.jsonl").exists(), "no SOOK-Real lm files here")
class PaperTableTests(unittest.TestCase):
    def test_main_table_with_seeds_intervals_and_marks(self):
        with TemporaryDirectory() as tmp:
            runs = Path(tmp)
            v = runs / "lm-Qwen3-8B-real-v3" / "eval-real-v3-rest"
            for seed in (777, 911):
                scripted(v / f"cad+-s{seed}", "rs-test", leak=True, limit=30)
                scripted(v / f"view-cut-bal-s{seed}", "rs-test", leak=False, limit=30)
            scripted(runs / "lm-Qwen3-8B" / "eval-real-v2" / "base", "rs-test", leak=True, limit=30)
            scripted(runs / "api-lm" / "openai_gpt-oss-120b-real-v3-answer", "rs-test", leak=True, limit=30)
            tables = T.main(["--runs", str(runs), "--tables", "main", "prompt", "--ci", "--draws", "200"])
            single = next(t for t in tables if t.name == "main-2-Qwen3-8B")  # Cited, Statute, Appeal
            rows = {label: cells for label, cells, _ in single.rows}
            self.assertEqual(set(rows), {"Base model", "SFT (CAD)", "Ours: scope as list"})
            at = 3 * [g for g, _ in single.groups].index("Statute")  # all 4, leaked, apply
            sft, ours = rows["SFT (CAD)"][at:at + 3], rows["Ours: scope as list"][at:at + 3]
            self.assertTrue(sft[1].startswith("100.0") and "(s=2)" in sft[1])  # every leakable output leaks
            self.assertTrue(ours[1].startswith("0.0") and ours[1].endswith("▲"))  # better than SFT after Holm
            self.assertTrue(ours[0].startswith("100.0") and ours[0].endswith("▲"))
            self.assertFalse(sft[1].endswith(("▲", "▼")))  # SFT is the reference
            tex = (runs / "paper-tables" / "main-2-Qwen3-8B.tex").read_text()
            self.assertIn("\\toprule", tex)
            self.assertIn("blacktriangle", tex)
            self.assertEqual(T.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
            prompt = next(t for t in tables if t.name == "prompt")
            self.assertEqual([label for label, _, _ in prompt.rows], [])  # rs-test is not one of its sets
            self.assertFalse((runs / "paper-tables" / "prompt.tex").exists())


    def test_rows_are_scored_on_the_reference_runs_families(self):
        with TemporaryDirectory() as tmp:  # the prompt table's 8B rows on the API runs' families (docs/54 item 12)
            runs = Path(tmp)
            api = scripted(runs / "api-lm" / "openai_gpt-oss-120b-real-v3", "rs-test", leak=True, limit=8)
            scripted(runs / "lm-Qwen3-8B" / "eval-real-v2" / "base", "rs-test", leak=False, limit=30)
            r, seen = T.Runs(runs), []
            value = r.value
            r.value = lambda f, s, w, g=None, keep=None: seen.append((f[0].name, len(keep or ()))) or value(f, s, w, g, keep)
            rows = [("api", ["api-lm"], ["openai_gpt-oss-120b-real-v3"], None, False),
                    ("base", ["lm-Qwen3-8B"], ["base"], None, False)]
            T.metric_table(r, "t", "", (("rs-test", None),), rows, keep_from=(["api-lm"], ["openai_gpt-oss-120b-real-v3"]))
            self.assertEqual({n for _, n in seen}, {api["factorial"]["families"]})

if __name__ == "__main__":
    unittest.main()

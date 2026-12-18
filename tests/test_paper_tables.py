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
            single = next(t for t in tables if t.name == "main-single-Qwen3-8B")
            rows = {label: cells for label, cells, _ in single.rows}
            self.assertEqual(set(rows), {"Base model", "SFT (CAD)", "Ours: scope as list"})
            statute = [g for g, _ in single.groups].index("Statute")
            sft, ours = rows["SFT (CAD)"][2 * statute:2 * statute + 2], rows["Ours: scope as list"][2 * statute:2 * statute + 2]
            self.assertTrue(sft[1].startswith("+") and not sft[1].startswith("+0.0"))  # leaks in every after family
            self.assertTrue(ours[1].startswith("+0.0") and ours[1].endswith("†"))  # no leak, and differs from SFT
            self.assertIn("[", ours[0])
            self.assertTrue((runs / "paper-tables" / "main-single-Qwen3-8B.tex").exists())
            tex = (runs / "paper-tables" / "main-single-Qwen3-8B.tex").read_text()
            self.assertIn("\\toprule", tex)
            self.assertIn("$^\\dagger$", tex)
            prompt = next(t for t in tables if t.name == "prompt")
            self.assertEqual([label for label, _, _ in prompt.rows], [])  # rs-test is not one of its sets
            self.assertFalse((runs / "paper-tables" / "prompt.tex").exists())


if __name__ == "__main__":
    unittest.main()

"""Per-cell errors of the 2x2 for eval folders side by side (CPU, reads metrics.json and predictions).

  python scripts/factorial_cells.py experiments/runs/lm-Qwen3-8B/eval/cad+-s777 \
      experiments/runs/lm-Qwen3-8B/eval/cad+-s777-oracleview [--split f-test]

E_C10/E_C11 are split by when the correction is logged (before or after the cutoff): in "after" families the
two cells share the gold, so their gap is the leak effect; in "before" families the gap is the apply cost.
For ra-test read --group reversed: in affirmed appeals the Supreme Court ruling changes nothing, so a model that
answers "set_aside" whenever a second ruling is shown is wrong there without any leak.
On SOOK-Real splits the run is rescored from its predictions (docs/54): all4 (families with all four cells right),
leaked (leakable outputs that took the late value) and leak_effect over after families whose C10 and C11 golds agree
(none in rj-test, so "-" there).
"""
import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parents[1])]
from scripts import paired_bootstrap as B  # noqa: E402

NEW = ("all4", "leaked")
KEYS = ("E_C00", "E_C01", "E_C10_before", "E_C11_before", "E_C10_after", "E_C11_after", "leak_effect", "apply_cost",
        "revise_cost", "interaction")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--split", default="f-test")
    p.add_argument("--group", help="a named subset of a SOOK-Real split: reversed (ra-test), text_differs (rs-test); "
                                   "the joint column then stays that of the whole split")
    args = p.parse_args(argv)
    print("| run | joint | " + " | ".join(NEW + KEYS) + " |")
    print("|---|---:|" + "---:|" * len(NEW + KEYS))
    for folder in args.folders:
        m = json.loads((folder / args.split / "metrics.json").read_text())
        fac = m.get("groups", {}).get(args.group, {}) if args.group else m.get("factorial", {})
        cells = [None, None] + [fac.get(k, {}).get("rate") for k in KEYS]
        pt = B.rescore(folder, args.split, args.group)
        if pt:
            cells[:2] = pt["all4"], pt["leaked"]
            cells[len(NEW) + KEYS.index("leak_effect")] = pt["leak_effect"]
        print(f"| {folder.name} | {100 * m['joint']:.1f} | "
              + " | ".join("-" if v is None else f"{100 * v:.1f}" for v in cells) + " |")


if __name__ == "__main__":
    main()

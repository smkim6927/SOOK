"""Per-cell errors of the 2x2 for eval folders side by side (CPU, reads metrics.json only).

  python scripts/factorial_cells.py experiments/runs/lm-Qwen3-8B/eval/cad+-s777 \
      experiments/runs/lm-Qwen3-8B/eval/cad+-s777-oracleview [--split f-test]

E_C10/E_C11 are split by when the correction is logged (before or after the cutoff): in "after" families the
two cells share the gold, so their gap is the leak effect; in "before" families the gap is the apply cost.
"""
import argparse
import json
from pathlib import Path

KEYS = ("E_C00", "E_C01", "E_C10_before", "E_C11_before", "E_C10_after", "E_C11_after", "leak_effect", "apply_cost",
        "revise_cost", "interaction")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--split", default="f-test")
    args = p.parse_args(argv)
    print("| run | joint | " + " | ".join(KEYS) + " |")
    print("|---|---:|" + "---:|" * len(KEYS))
    for folder in args.folders:
        m = json.loads((folder / args.split / "metrics.json").read_text())
        fac = m.get("factorial", {})
        cells = [fac.get(k, {}).get("rate") for k in KEYS]
        print(f"| {folder.name} | {100 * m['joint']:.1f} | "
              + " | ".join("-" if v is None else f"{100 * v:.1f}" for v in cells) + " |")


if __name__ == "__main__":
    main()

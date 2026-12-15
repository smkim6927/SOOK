"""Build the SOOK-JTD 2x2 factorial (time constraint x evidence revision; benchmarks/joint_dependency/factorial.py).

  python scripts/build_jtd_factorial.py [--output data/processed/jtd-factorial] [--seed 911]

Writes one JSONL per split (four cases per family) and manifest.json (counts, sha256, sizes, seed).
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from benchmarks.joint_dependency import factorial  # noqa: E402

SIZES = {"train": 600, "dev": 150, "test": 300, "test_ood_depth": 150, "test_ood_ops": 150, "test_ood_roles": 150,
         "test_ood_time": 150, "test_ood_arity": 150}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output", type=Path, default=ROOT / "data/processed/jtd-factorial")
    p.add_argument("--seed", type=int, default=911)
    p.add_argument("--scale", type=float, default=1.0, help="multiply every split size (smoke runs)")
    p.add_argument("--splits", nargs="+", help="only these splits (e.g. a fresh test set under a new --seed)")
    args = p.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"benchmark": "SOOK-JTD factorial", "release": "1.0", "seed": args.seed, "cells": factorial.CELLS,
                "sizes": {}, "files": {}, "counts": {}}
    for split, n in SIZES.items():
        if args.splits and split not in args.splits:
            continue
        n = max(2, int(n * args.scale))
        cases = list(factorial.generate_split(split, n, args.seed))
        path = args.output / f"{split}.jsonl"
        text = "".join(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n" for c in cases)
        path.write_text(text, encoding="utf-8")
        manifest["sizes"][split] = n
        manifest["files"][path.name] = hashlib.sha256(text.encode()).hexdigest()
        manifest["counts"][split] = {"cases": len(cases), "levels": dict(Counter(c["level"] for c in cases[::4])),
                                     "after_cutoff": sum(c["factors"]["factorial"]["after_cutoff"] for c in cases[::4])}
        print(f"{split}: {len(cases)} cases, {n} families", flush=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

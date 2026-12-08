"""Build SOOK-JTD: JSONL per split and per controlled sweep, unseen-phrasebook copies of the test
splits, and manifest.json (configuration, counts per split/level/factor, SHA-256 of every file).

  python scripts/build_jtd.py [--output data/processed/jtd] [--seed 911] [--train 1200 ...]
  python scripts/build_jtd.py --release 2 [--output data/processed/jtd-v2]

Release 1 (default) is the v1 data, draw for draw. Release 2 (benchmarks/joint_dependency/logic.py)
adds clause operators, the neutral phrasebook, held-out operator / depth / role / time / arity
splits and a calibration split, in its own folder.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.joint_dependency import logic  # noqa: E402
from benchmarks.joint_dependency.generator import (BASE, HELDOUT_PAIRS, STRUCTURAL, SWEEPS, config_dict,  # noqa: E402
                                                   generate_split, generate_sweep, unseen)

FACTORS = ("events", "rules", "versions", "depth", "order", "exceptions", "corrections", "missing")
V2_FACTORS = ("compound", "compound_op", "distractors", "epoch")


def write(path, cases):
    with path.open("w", encoding="utf-8") as out:
        for case in cases:
            out.write(json.dumps(case, ensure_ascii=False) + "\n")


def counts(cases, extra=()):
    originals = [c for c in cases if c["variant"] == "original"]
    return {"cases": len(cases), "originals": len(originals), "counterfactuals": len(cases) - len(originals),
            "families": len({c["family_id"] for c in cases}),
            "by_level": dict(sorted(Counter(c["level"] for c in originals).items())),
            "by_factor": {f: dict(sorted(Counter(str(c["factors"][f]) for c in originals).items()))
                          for f in FACTORS + tuple(extra) if all(f in c["factors"] for c in originals)},
            "heldout": dict(Counter("+".join(c["heldout"]) or "none" for c in originals)),
            "insufficient_versions": sum("insufficient" in c["gold"]["versions"].values() for c in originals),
            "change_pairs": sum(bool(c["edit"]["must_change"]) for c in cases if c["edit"]),
            "no_change_pairs": sum(not c["edit"]["must_change"] for c in cases if c["edit"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--release", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output", type=Path, help="default: data/processed/jtd (release 1), jtd-v2 (release 2)")
    parser.add_argument("--seed", type=int, default=911)
    parser.add_argument("--train", type=int, default=1200)
    parser.add_argument("--dev", type=int, default=300)
    parser.add_argument("--test-iid", type=int, default=300)
    parser.add_argument("--test-heldout", type=int, default=300)
    parser.add_argument("--sweep", type=int, default=100, help="cases per value of each swept factor")
    parser.add_argument("--calibration", type=int, default=300, help="release 2")
    parser.add_argument("--ood", type=int, default=150, help="release 2: originals per held-out split")
    args = parser.parse_args(argv)
    args.output = args.output or ROOT / ("data/processed/jtd" if args.release == 1 else "data/processed/jtd-v2")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.release == 2:
        return build_v2(args)
    manifest = {"benchmark": "SOOK-JTD", "seed": args.seed, "files": {}, "counts": {},
                "config": {"sizes": {"train": args.train, "dev": args.dev, "test_iid": args.test_iid,
                                     "test_heldout": args.test_heldout, "sweep_per_value": args.sweep},
                           "heldout_pairs": [f"{k}:{t}" for k, t in HELDOUT_PAIRS],
                           "heldout_rule": "train/dev/test_iid: order <= 2, depth <= 2, seen kind:anchor pairs; "
                                           "test_heldout: order 3-4 or a held-out pair; unseen phrasebook in *-unseen",
                           "sweeps": {f: {"base": config_dict(base), "values": list(values)}
                                      for f, (base, values) in SWEEPS.items()},
                           "structural_factors": list(STRUCTURAL), "base": config_dict(BASE)}}
    files = {}
    for split in ("train", "dev", "test_iid", "test_heldout"):
        cases = list(generate_split(split, getattr(args, split), args.seed))
        files[split] = cases
        if split.startswith("test"):
            files[f"{split}-unseen"] = [unseen(c) for c in cases]
        print(f"{split}: {len(cases)} cases")
    for factor in SWEEPS:
        files[f"sweep-{factor}"] = list(generate_sweep(factor, args.sweep, args.seed))
        print(f"sweep-{factor}: {len(files[f'sweep-{factor}'])} cases")
    for name, cases in files.items():
        path = args.output / f"{name}.jsonl"
        write(path, cases)
        manifest["files"][path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "cases": len(cases)}
        manifest["counts"][name] = counts(cases)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(files)} files and manifest.json to {args.output}")


def build_v2(args):
    sizes = {"train": args.train, "dev": args.dev, "test_iid": args.test_iid, "calibration": args.calibration,
             **{s: args.ood for s in logic.HELDOUT}}
    manifest = {"benchmark": "SOOK-JTD", "release": "2.0", "seed": args.seed, "files": {}, "counts": {},
                "config": {"sizes": sizes, "sweep_per_value": args.sweep, "book": logic.BOOK,
                           "iid_ops": list(logic.IID_OPS), "all_ops": list(logic.ALL_OPS),
                           "heldout": logic.HELDOUT, "heldout_pairs": [f"{k}:{t}" for k, t in HELDOUT_PAIRS],
                           "sweeps": {"op": logic.SWEEP_OPS, "order": [2, 3, 4, 5],
                                      "base": config_dict(logic.SWEEP_BASE)}}}
    files = {}
    for split, n in sizes.items():
        files[split] = list(logic.generate_split(split, n, args.seed))
        print(f"{split}: {len(files[split])} cases", flush=True)
    for factor in ("op", "order"):
        files[f"sweep-{factor}"] = list(logic.generate_sweep(factor, args.sweep, args.seed))
        print(f"sweep-{factor}: {len(files[f'sweep-{factor}'])} cases", flush=True)
    for name, cases in files.items():
        path = args.output / f"{name}.jsonl"
        write(path, cases)
        manifest["files"][path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "cases": len(cases)}
        manifest["counts"][name] = counts(cases, V2_FACTORS)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(files)} files and manifest.json to {args.output}")


if __name__ == "__main__":
    main()

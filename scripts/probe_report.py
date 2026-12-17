"""One table of the probe splits of evaluation folders (CPU; reads metrics.json and the cached replies; docs/52).

  python scripts/probe_report.py experiments/runs/lm-Qwen3-8B-real-v3/eval-real-probes/*

Per folder and split: joint, the error of the constraint cells, the cost of applying a usable record (before
families), the leak effect (after families), and the scope step when the run has one. For the role split also
the share of twin pairs (one file, the cutoff naming either date) whose two C11 answers are both right.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "."]
from scripts.real_breakdown import predictions  # noqa: E402
from sook.lm import real as R  # noqa: E402


def pct(v):
    return "" if v is None else f"{100 * v:.1f}"


def twins(folder, split, real):
    """Share of role twin pairs with both leak-cell answers right; None when the replies are not there."""
    if not (folder / split / "replies.jsonl").exists():
        return None
    pred, pairs = predictions(folder, split), {}
    for i, c in R.load_inputs(split, real).items():
        if c["variant"] == "C11" and i in pred:
            pairs.setdefault(c["meta"]["twin"], []).append((pred[i] or {}) == R.golds(c))
    done = [all(v) for v in pairs.values() if len(v) == 2]
    return sum(done) / len(done) if done else None


def rows(folder, real):
    out = []
    for path in sorted(folder.glob("*/metrics.json")):
        m, split = json.loads(path.read_text()), path.parent.name
        f, scope = m.get("factorial") or {}, m.get("scope") or {}
        rate = lambda k: (f.get(k) or {}).get("rate")  # noqa: E731
        out.append([folder.name, split, str(f.get("families", "")), pct(m.get("joint")), pct(rate("E_C10")), pct(rate("E_C11")),
                    pct(rate("apply_cost")), pct(rate("leak_effect")), pct(scope.get("exact")), pct(scope.get("rule_exact")),
                    pct(twins(folder, split, real)) if split.startswith("rr-") else ""])
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--real", type=Path, default=Path("data/processed/real"))
    args = p.parse_args(argv)
    print("| run | split | families | joint | E_C10 | E_C11 | apply cost | leak effect | scope exact | rule exact | twin pairs right |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for folder in args.folders:
        for r in rows(folder, args.real):
            print("| " + " | ".join(r) + " |")


if __name__ == "__main__":
    main()

"""Family-level bootstrap intervals for the 2x2 metrics, paired across methods (CPU; docs/53).

  python scripts/paired_bootstrap.py --split ms-test \\
      --a experiments/runs/lm-Qwen3-8B-real-v3/eval-real-v3/view-cut-bal-s{777,911,4041} \\
      --b experiments/runs/lm-Qwen3-8B-real-v3/eval-real-v3/cad+-s{777,911,4041} \\
      [--data data/processed/lm-real-v3] [--group reversed] [--draws 2000] [--json out.json]

Each folder is one run (one seed) of a method on the split, read from its predictions.jsonl; a method's value
is the mean over its seeds. One draw resamples the families of the split with replacement, and each method's seeds
with replacement, and computes every metric for both methods on the same families: the interval of A - B carries
the family and the seed variance (docs/54, 4). Families missing from any folder (a run with --limit) are dropped
from all, and the count is printed. Without --b the intervals of A alone are printed. --by-law repeats the table
for each statute of the split (docs/54, 5). Point values equal those in metrics.json (same rows).

  all4         share of families with all four cells right (the main accuracy; docs/54, 3)
  leaked       outputs of after-family C11 cells that take the value the late records give, over the outputs
               where that value is not the gold (the main leak measure; docs/54, 1)
  apply_cost   E_C11 - E_C10 over "before" families: a record that must be applied is not
  joint        share of the four cells right (mean over cells)
  leak_effect  E_C11 - E_C10 over "after" families whose C10 and C11 share the gold (none in rj; docs/54, 2)
  E_<cell>     error of a cell; revise_cost = E_C01 - E_C00, interaction = E11 - E10 - E01 + E00
p: two-sided, from the bootstrap standard error of A - B (normal approximation), so Holm can use small p.
"""
import math
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from sook.lm import real as R  # noqa: E402
from sook.lm.cfr import outputs_of  # noqa: E402

METRICS = ("all4", "leaked", "apply_cost", "joint", "leak_effect", "E_C00", "E_C01", "E_C10", "E_C11", "revise_cost",
           "interaction")
SIGNED = ("leak_effect", "apply_cost", "revise_cost", "interaction")
LOWER = ("leaked", "apply_cost", "leak_effect", "E_C00", "E_C01", "E_C10", "E_C11")  # lower is better
PROBES = ("-stay", "-cross", "-shiftin", "-shiftout")


def default_data(split):
    """The lm folder a split's examples come from, by its name (probe splits and the role and long sets)."""
    probe = split.endswith(PROBES) or split[:2] in ("rr", "rl")
    return ROOT / "data/processed" / ("lm-real-probes" if probe else "lm-real-v3")


def read(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


EXAMPLES = {}


def family_rows(folder, split, data, group=None):
    """{family: (right of C00..C11, after, C10 and C11 share the gold, (leaked outputs, leakable outputs))} of one
    run, from its predictions and the split's examples."""
    key = str(Path(data) / f"{split}.jsonl")
    examples = EXAMPLES.setdefault(key, read(key))
    got = {r["id"]: outputs_of(r.get("prediction")) for r in read(Path(folder) / split / "predictions.jsonl")}
    examples = [e for e in examples if e["id"] in got]  # a run with --limit scored a subset of the families
    rows = R.fam_rows(examples, got)
    if group:
        rows = R.groups(rows).get(group, [])
    return {r["family"]: (tuple(float(r[c]) for c in R.CELLS), bool(r["after"]), bool(r.get("same_gold", True)),
                          r.get("leaked", (0, 0))) for r in rows}


def align(runs, keep=None):
    """(family ids, per-run arrays, after, same gold) over the families every run has (and in `keep`, if given).
    Per run: right [family, cell], leaked hits [family], leakable outputs [family]."""
    common = sorted(set.intersection(*(set(r) for r in runs), *([set(keep)] if keep is not None else [])))
    if not common:
        raise SystemExit("no family is shared by every run")
    after = np.array([runs[0][f][1] for f in common])
    same = np.array([runs[0][f][2] for f in common])
    for r in runs[1:]:
        if any(r[f][1] != a for f, a in zip(common, after, strict=True)):
            raise SystemExit("the runs disagree on which families are 'after' families: different test files?")
    arrays = [(np.array([r[f][0] for f in common]), np.array([float(r[f][3][0]) for f in common]),
               np.array([float(r[f][3][1]) for f in common])) for r in runs]
    return common, arrays, after, same


def metrics(run, after, same, counts):
    """Every metric for weight vectors `counts` [draw, family] (one row of ones is the plain estimate);
    run: (right [family, cell], leaked hits, leakable outputs) of one run. Returns {metric: [draw]}."""
    right, hits, leakable = run
    n = counts.sum(1)
    na, nb = counts @ (after & same), counts @ ~after
    s = {c: counts @ right[:, i] for i, c in enumerate(R.CELLS)}
    sa = {c: counts @ (right[:, i] * (after & same)) for i, c in enumerate(R.CELLS)}
    sb = {c: counts @ (right[:, i] * ~after) for i, c in enumerate(R.CELLS)}
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"joint": sum(s.values()) / (4 * n), "all4": counts @ right.prod(1) / n,
               "leaked": (counts @ hits) / (counts @ leakable)}
        out.update({f"E_{c}": 1 - s[c] / n for c in R.CELLS})
        out["leak_effect"] = (sa["C10"] - sa["C11"]) / na
        out["apply_cost"] = (sb["C10"] - sb["C11"]) / nb
        out["revise_cost"] = (s["C00"] - s["C01"]) / n
        out["interaction"] = (s["C10"] - s["C11"] + s["C01"] - s["C00"]) / n
    return out


def method_values(runs, after, same, counts, seeds=None):
    """Mean over a method's runs of every metric: {metric: [draw]}. `seeds` [draw, S]: which runs each draw takes
    (resampled with replacement); None takes every run once."""
    # shortcut: three seeds resampled is a coarse estimate of the seed variance; more seeds tighten it
    each = {m: np.stack([v[m] for v in (metrics(r, after, same, counts) for r in runs)]) for m in METRICS}
    if seeds is None:
        return {m: v.mean(0) for m, v in each.items()}
    cols = np.arange(seeds.shape[0])
    return {m: v[seeds, cols[:, None]].mean(1) for m, v in each.items()}


def interval(values):
    finite = values[np.isfinite(values)]
    return [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))] if len(finite) else [None, None]


def point(runs, keep=None):
    """{metric: mean over the runs} without resampling."""
    _, arrays, after, same = align(runs, keep)
    values = method_values(arrays, after, same, np.ones((1, len(after))))
    return {m: (float(v[0]) if np.isfinite(v[0]) else None) for m, v in values.items()}


def rescore(folder, split, group=None):
    """point() of one run from its predictions; None when the predictions, the split's examples or the group's
    families are not there (synthetic splits, a group no family is in)."""
    data = default_data(split)
    if not (Path(folder) / split / "predictions.jsonl").exists() or not (data / f"{split}.jsonl").exists():
        return None
    try:
        return point([family_rows(folder, split, data, group)])
    except SystemExit:
        return None


def compare(a_runs, b_runs=None, draws=2000, seed=0, keep=None):
    """{metric: {a, a_ci, a_seeds, b, b_ci, b_seeds, diff, diff_ci, p}} for runs given as family_rows() dicts."""
    families, arrays, after, same = align(a_runs + (b_runs or []), keep)
    nf, na = len(families), len(a_runs)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(nf, np.full(nf, 1 / nf), size=draws).astype(float)
    pick = lambda k: rng.integers(0, k, size=(draws, k))  # noqa: E731
    ones = np.ones((1, nf))
    ra, rb = arrays[:na], arrays[na:]
    point_a, boot_a = method_values(ra, after, same, ones), method_values(ra, after, same, counts, pick(len(ra)))
    seeds_a = {m: [float(metrics(r, after, same, ones)[m][0]) for r in ra] for m in METRICS}
    if b_runs:
        point_b, boot_b = method_values(rb, after, same, ones), method_values(rb, after, same, counts, pick(len(rb)))
        seeds_b = {m: [float(metrics(r, after, same, ones)[m][0]) for r in rb] for m in METRICS}
    out = {"families": nf, "after": int(after.sum()), "runs_a": na, "runs_b": len(rb), "metrics": {}}
    for m in METRICS:
        row = {"a": float(point_a[m][0]), "a_ci": interval(boot_a[m]), "a_seeds": seeds_a[m]}
        if b_runs:
            diff, d = boot_a[m] - boot_b[m], float(point_a[m][0] - point_b[m][0])
            finite = diff[np.isfinite(diff)]
            se = float(finite.std()) if len(finite) > 1 else 0.0
            p = None if not np.isfinite(d) else (math.erfc(abs(d) / (se * math.sqrt(2))) if se > 0 else float(d == 0))
            row.update(b=float(point_b[m][0]), b_ci=interval(boot_b[m]), b_seeds=seeds_b[m], diff=d,
                       diff_ci=interval(diff), p=p)
        out["metrics"][m] = row
    return out


def fmt(v, ci=None, signed=False):
    if v is None or not np.isfinite(v):
        return "-"
    text = f"{100 * v:+.1f}" if signed else f"{100 * v:.1f}"
    return text + (f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]" if ci and ci[0] is not None else "")


def table(res, a_name="A", b_name="B"):
    two = res["runs_b"] > 0
    lines = [f"families {res['families']} (after {res['after']}); runs: {a_name} {res['runs_a']}"
             + (f", {b_name} {res['runs_b']}" if two else ""), "",
             f"| metric | {a_name} |" + (f" {b_name} | {a_name} - {b_name} | p |" if two else ""),
             "|---|---:|" + ("---:|---:|---:|" if two else "")]
    for m, r in res["metrics"].items():
        signed = m in SIGNED
        cells = [fmt(r["a"], r["a_ci"], signed)]
        if two:
            p = r["p"]
            cells += [fmt(r["b"], r["b_ci"], signed), fmt(r["diff"], r["diff_ci"], True),
                      "-" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines.append("")
    for m in ("all4", "leaked", "apply_cost"):  # the seeds behind the means
        r = res["metrics"][m]
        each = lambda xs, m=m: ", ".join(fmt(x, signed=m in SIGNED) for x in xs)  # noqa: E731
        lines.append(f"per seed {m}: {a_name} [{each(r['a_seeds'])}]" + (f", {b_name} [{each(r['b_seeds'])}]" if two else ""))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", required=True)
    p.add_argument("--a", type=Path, nargs="+", required=True, help="run folders (seeds) of method A")
    p.add_argument("--b", type=Path, nargs="*", default=[], help="run folders (seeds) of method B")
    p.add_argument("--data", type=Path, help="the lm folder of the split (default: by the split's name)")
    p.add_argument("--group", help="a named subset of the split's families (reversed, text_differs, ...)")
    p.add_argument("--by-law", action="store_true", help="also one table per statute of the split")
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    data = args.data or default_data(args.split)
    load = lambda fs: [family_rows(f, args.split, data, args.group) for f in fs]  # noqa: E731
    res = compare(load(args.a), load(args.b) or None, args.draws, args.seed)
    name = lambda fs: fs[0].name.rsplit("-s", 1)[0] if fs else ""  # noqa: E731
    print(f"{args.split}{f' ({args.group})' if args.group else ''}")
    print(table(res, name(args.a) or "A", name(args.b) or "B"))
    if args.by_law:
        rows = R.groups(R.fam_rows(read(Path(data) / f"{args.split}.jsonl"), {}))
        for law in sorted(k for k in rows if k.startswith("law_")):
            keep = {r["family"] for r in rows[law]}
            print(f"\n{args.split}, {law[4:]} ({len(keep)} families)")
            print(table(compare(load(args.a), load(args.b) or None, args.draws, args.seed, keep), name(args.a) or "A",
                        name(args.b) or "B"))
    if args.json:
        args.json.write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    main()

"""Family-level bootstrap intervals for the 2x2 metrics, paired across methods (CPU; docs/53).

  python scripts/paired_bootstrap.py --split ms-test \\
      --a experiments/runs/lm-Qwen3-8B-real-v3/eval-real-v3/view-cut-bal-s{777,911,4041} \\
      --b experiments/runs/lm-Qwen3-8B-real-v3/eval-real-v3/cad+-s{777,911,4041} \\
      [--data data/processed/lm-real-v3] [--group reversed] [--draws 2000] [--json out.json]

Each folder is one run (one seed) of a method on the split, read from its predictions.jsonl; a method's value
is the mean over its seeds. One draw resamples the families of the split with replacement and computes every
metric for both methods on the same families, so the interval of A - B accounts for families that are hard for
both. Families missing from any folder (a run with --limit) are dropped from all, and the count is printed.
Without --b the intervals of A alone are printed. The point values equal those in metrics.json (same rows).

  joint        share of the four cells answered right (every output of a cell)
  E_<cell>     error of a cell; leak_effect = E_C11 - E_C10 over "after" families, apply_cost the same over
               "before" families, revise_cost = E_C01 - E_C00, interaction = E11 - E10 - E01 + E00
p is the two-sided bootstrap p-value of A - B = 0 (twice the smaller tail), resolution 1 / draws.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from sook.lm import real as R  # noqa: E402
from sook.lm.cfr import outputs_of  # noqa: E402

METRICS = ("joint", "E_C00", "E_C01", "E_C10", "E_C11", "leak_effect", "apply_cost", "revise_cost", "interaction")
SIGNED = ("leak_effect", "apply_cost", "revise_cost", "interaction")
PROBES = ("-stay", "-cross", "-shiftin", "-shiftout")


def default_data(split):
    """The lm folder a split's examples come from, by its name (probe splits and the role and long sets)."""
    probe = split.endswith(PROBES) or split[:2] in ("rr", "rl")
    return ROOT / "data/processed" / ("lm-real-probes" if probe else "lm-real-v3")


def read(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def family_rows(folder, split, data, group=None):
    """{family: (right of C00, C01, C10, C11; after)} of one run, from its predictions and the split's examples."""
    examples = read(Path(data) / f"{split}.jsonl")
    got = {r["id"]: outputs_of(r.get("prediction")) for r in read(Path(folder) / split / "predictions.jsonl")}
    examples = [e for e in examples if e["id"] in got]  # a run with --limit scored a subset of the families
    rows = R.fam_rows(examples, got)
    if group:
        rows = R.groups(rows).get(group, [])
    return {r["family"]: (tuple(float(r[c]) for c in R.CELLS), bool(r["after"])) for r in rows}


def align(runs):
    """(family ids, rights array [run, family, cell], after array [family]) over the families every run has."""
    common = sorted(set.intersection(*(set(r) for r in runs)))
    if not common:
        raise SystemExit("no family is shared by every run")
    after = np.array([runs[0][f][1] for f in common])
    for r in runs[1:]:
        if any(r[f][1] != a for f, a in zip(common, after, strict=True)):
            raise SystemExit("the runs disagree on which families are 'after' families: different test files?")
    return common, np.array([[r[f][0] for f in common] for r in runs]), after


def metrics(right, after, counts):
    """Every metric for weight vectors `counts` [draw, family] (one row of ones is the plain estimate);
    right: [family, cell] of one run. Returns {metric: [draw]}."""
    n = counts.sum(1)
    na, nb = counts @ after, counts @ ~after
    s = {c: counts @ right[:, i] for i, c in enumerate(R.CELLS)}
    sa = {c: counts @ (right[:, i] * after) for i, c in enumerate(R.CELLS)}
    sb = {c: counts @ (right[:, i] * ~after) for i, c in enumerate(R.CELLS)}
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"joint": sum(s.values()) / (4 * n)}
        out.update({f"E_{c}": 1 - s[c] / n for c in R.CELLS})
        out["leak_effect"] = (sa["C10"] - sa["C11"]) / na
        out["apply_cost"] = (sb["C10"] - sb["C11"]) / nb
        out["revise_cost"] = (s["C00"] - s["C01"]) / n
        out["interaction"] = (s["C10"] - s["C11"] + s["C01"] - s["C00"]) / n
    return out


def method_values(rights, after, counts):
    """Mean over a method's runs of every metric: {metric: [draw]}."""
    each = [metrics(r, after, counts) for r in rights]
    return {m: np.mean([e[m] for e in each], axis=0) for m in METRICS}


def interval(values):
    finite = values[np.isfinite(values)]
    return [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))] if len(finite) else [None, None]


def compare(a_runs, b_runs=None, draws=2000, seed=0):
    """{metric: {a, a_ci, b, b_ci, diff, diff_ci, p}} for runs given as family_rows() dicts."""
    families, right, after = align(a_runs + (b_runs or []))
    nf = len(families)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(nf, np.full(nf, 1 / nf), size=draws).astype(float)
    ones = np.ones((1, nf))
    ra, rb = right[:len(a_runs)], right[len(a_runs):]
    point_a, boot_a = method_values(ra, after, ones), method_values(ra, after, counts)
    out = {"families": nf, "after": int(after.sum()), "runs_a": len(a_runs), "runs_b": len(b_runs or []), "metrics": {}}
    for m in METRICS:
        row = {"a": float(point_a[m][0]), "a_ci": interval(boot_a[m])}
        if b_runs:
            point_b, boot_b = method_values(rb, after, ones), method_values(rb, after, counts)
            diff = boot_a[m] - boot_b[m]
            finite = diff[np.isfinite(diff)]
            tail = min((finite <= 0).mean(), (finite >= 0).mean()) if len(finite) else None
            row.update(b=float(point_b[m][0]), b_ci=interval(boot_b[m]), diff=float(point_a[m][0] - point_b[m][0]),
                       diff_ci=interval(diff), p=None if tail is None else float(min(1.0, 2 * tail)))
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
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", required=True)
    p.add_argument("--a", type=Path, nargs="+", required=True, help="run folders (seeds) of method A")
    p.add_argument("--b", type=Path, nargs="*", default=[], help="run folders (seeds) of method B")
    p.add_argument("--data", type=Path, help="the lm folder of the split (default: by the split's name)")
    p.add_argument("--group", help="a named subset of the split's families (reversed, text_differs, ...)")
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
    if args.json:
        args.json.write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    main()

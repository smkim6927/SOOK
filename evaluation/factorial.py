"""Analysis of the SOOK-JTD 2x2 factorial (time constraint T x evidence revision R) from jtd_llm predictions.

  python -m evaluation.factorial RUN [RUN ...] --data data/processed/jtd-factorial [--json out.json]

For every RUN/<condition>/<split>/predictions.jsonl whose split is a factorial split:

  E[cell]       error rate (1 - joint exact match) of C00, C01, C10, C11
  interaction   I = E11 - E10 - E01 + E00; I > 0 means time and revision together fail more than the sum
                of their separate effects
  revise        on R=1 cases, outputs that differ from the R=0 sibling: predicted at the new value
  preserve      on R=1 cases, outputs that do not differ from the R=0 sibling: predicted unchanged and right
  leaked        C11 cases whose correction is logged after the cutoff (it must be ignored): outputs where
                the prediction takes the value they would have if the correction were used
All with 95% family-bootstrap intervals (evaluation.joint_metrics.cluster_bootstrap).
"""
import argparse
import copy
import json
from pathlib import Path

from benchmarks.joint_dependency.resolver import outputs, resolve
from evaluation.joint_metrics import cluster_bootstrap

CELLS = ("C00", "C01", "C10", "C11")


def predicted(pred):
    """A prediction in resolver `outputs` form ({rule: version, decision: (label, amount)})."""
    pred = pred or {}
    out = {str(k): str(v) for k, v in (pred.get("versions") or {}).items()}
    for d, v in (pred.get("decisions") or {}).items():
        if isinstance(v, dict):
            out[str(d)] = (v.get("label"), v.get("amount"))
    return out


def gold_outputs(case):
    return outputs(resolve(case["input"], case["input"]["question"]["known_at"]))


def leaked_outputs(case):
    """Outputs of a C11 case if its correction (logged after the cutoff) were used."""
    data = copy.deepcopy(case["input"])
    data["corrections"][0]["recorded"] = data["question"]["known_at"]
    return outputs(resolve(data, data["question"]["known_at"]))


def rows(cases, preds):
    """One row per family with per-cell correctness and field-level revise/preserve/leak counts."""
    by_fam = {}
    for c in cases:
        by_fam.setdefault(c["family_id"], {})[c["variant"]] = c
    out = []
    for fam, cells in sorted(by_fam.items()):
        if set(cells) != set(CELLS):
            continue
        gold = {k: gold_outputs(v) for k, v in cells.items()}
        pred = {k: predicted(preds.get(v["case_id"])) for k, v in cells.items()}
        row = {"family": fam, "after": cells["C00"]["factors"]["factorial"]["after_cutoff"],
               "level": cells["C00"]["level"]}
        for k in CELLS:
            row[k] = all(pred[k].get(f) == g for f, g in gold[k].items())
        for t in (0, 1):
            g0, g1, p1 = gold[f"C{t}0"], gold[f"C{t}1"], pred[f"C{t}1"]
            rev = [f for f in g1 if g1[f] != g0[f]]
            keep = [f for f in g1 if g1[f] == g0[f]]
            row[f"revise_T{t}"] = (sum(p1.get(f) == g1[f] for f in rev), len(rev))
            row[f"preserve_T{t}"] = (sum(p1.get(f) == g1[f] for f in keep), len(keep))
        if row["after"]:
            leak, g = leaked_outputs(cells["C11"]), gold["C11"]
            diff = [f for f in g if leak[f] != g[f]]
            row["leaked"] = (sum(pred["C11"].get(f) == leak[f] for f in diff), len(diff))
        out.append(row)
    return out


def _err(sample, cell):
    return 1 - sum(r[cell] for r in sample) / len(sample) if sample else None


def _inter(sample):
    if not sample:
        return None
    e = {c: _err(sample, c) for c in CELLS}
    return e["C11"] - e["C10"] - e["C01"] + e["C00"]


def _frac(sample, key_):
    pairs = [r[key_] for r in sample if key_ in r]
    total = sum(n for _, n in pairs)
    return sum(h for h, _ in pairs) / total if total else None


def summarize(fam_rows):
    ci = lambda f: cluster_bootstrap(fam_rows, f, unit="family", draws=1000) if len(fam_rows) > 1 else None  # noqa: E731
    res = {"families": len(fam_rows)}
    all4 = lambda s: sum(all(r[c] for c in CELLS) for r in s) / len(s) if s else None  # noqa: E731
    res["all_cells"] = {"rate": all4(fam_rows), "ci": ci(all4)}  # families with every cell right
    for c in CELLS:
        res[f"E_{c}"] = {"rate": _err(fam_rows, c), "ci": ci(lambda s, c=c: _err(s, c))}
    res["interaction"] = {"rate": _inter(fam_rows), "ci": ci(_inter)}
    for k in ("revise_T0", "preserve_T0", "revise_T1", "preserve_T1", "leaked"):
        res[k] = {"rate": _frac(fam_rows, k), "ci": ci(lambda s, k=k: _frac(s, k))}
    # The correction's own timing. In "after" families C1 is logged after K, so C11 and C10 have the same gold
    # and differ only by a correction the query must not see: E_C11 - E_C10 there is pure leakage. In
    # "before" families the correction applies under the cutoff.
    for half, keep in (("before", False), ("after", True)):
        part = [r for r in fam_rows if r["after"] == keep]
        ci_part = lambda f, part=part: cluster_bootstrap(part, f, unit="family", draws=1000) if len(part) > 1 else None  # noqa: E731
        for c in ("C10", "C11"):
            res[f"E_{c}_{half}"] = {"rate": _err(part, c), "ci": ci_part(lambda s, c=c: _err(s, c))}
        diff = lambda s: None if not s else _err(s, "C11") - _err(s, "C10")  # noqa: E731
        if keep:  # only families whose C10 and C11 share the gold: elsewhere the gap is not leakage
            part = [r for r in part if r.get("same_gold", True)]
            ci_part = lambda f, part=part: cluster_bootstrap(part, f, unit="family", draws=1000) if len(part) > 1 else None  # noqa: E731
        res["leak_effect" if keep else "apply_cost"] = {"rate": diff(part), "ci": ci_part(diff)}
    res["revise_cost"] = {"rate": None if not fam_rows else _err(fam_rows, "C01") - _err(fam_rows, "C00"),
                          "ci": ci(lambda s: _err(s, "C01") - _err(s, "C00"))}
    return res


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def analyse_run(run, data):
    found = {}
    splits = {p.stem: load(p) for p in data.glob("*.jsonl")}
    for path in sorted(run.glob("*/*/predictions.jsonl")):
        cond, split = path.parent.parent.name, path.parent.name
        if split not in splits:
            continue
        preds = {r["case_id"]: r.get("prediction") for r in load(path)}
        found[f"{cond}/{split}"] = summarize(rows(splits[split], preds))
    return found


def _pct(cell, signed=False):
    if cell["rate"] is None:
        return "-"
    fmt = "{:+.1f}" if signed else "{:.1f}"
    out = fmt.format(100 * cell["rate"])
    return out + (f" [{100 * cell['ci'][0]:.1f}, {100 * cell['ci'][1]:.1f}]" if cell.get("ci") else "")


SIGNED = ("interaction", "revise_cost", "apply_cost", "leak_effect")


def table(results):
    cols = ("E_C00", "E_C01", "E_C10", "E_C11", "interaction", "revise_cost", "apply_cost", "leak_effect",
            "revise_T1", "preserve_T1", "leaked")
    lines = ["| run / condition / split | families | " + " | ".join(cols) + " |", "|---|---:|" + "---:|" * len(cols)]
    for name, r in results.items():
        lines.append(f"| {name} | {r['families']} | " +
                     " | ".join(_pct(r[c], c in SIGNED) if c in r else "-" for c in cols) + " |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--data", type=Path, default=Path("data/processed/jtd-factorial"))
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    results = {f"{run.name}/{k}": v for run in args.runs for k, v in analyse_run(run, args.data).items()}
    print(table(results))
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

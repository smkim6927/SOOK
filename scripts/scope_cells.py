"""Scope step of scope-then-answer runs (docs/44) per split, pooled IID/OOD (H15), and per factorial cell
(CPU; reads summary.json, scopes.jsonl and the data only).

  python scripts/scope_cells.py experiments/runs/lm-Qwen3-8B/eval/view-cut-s777 [more eval folders]

The pooled rows use the test splits only. A dev eval folder (sook.lm.evaluate --splits dev) gets one row
per source as well.

On f-* splits the cases with a cutoff (C10, C11) are also split by whether the correction is logged after the
cutoff. over-cut: the model listed a record that is not late, so the rewrite removes evidence the answer may
need. under-cut: it missed a late record (or did not parse), so the rewrite keeps a leak.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sook.lm import view as V  # noqa: E402


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}"


def scopes(split_dir, inputs, tag):
    """{example id: (predicted ids or None, gold ids)} from the scope replies cached under `tag`."""
    want = {i: hashlib.sha256((tag + V.scope_prompt(d)).encode()).hexdigest()[:16]
            for i, d in inputs.items() if V.cutoff(d) is not None} if tag else None
    out = {}
    with (split_dir / "scopes.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in inputs and (want is None or want.get(r["id"]) == r["key"]):
                out[r["id"]] = (V.parse_scope(r["reply"]), V.late_records(inputs[r["id"]]))
    return out


def cut_errors(pairs):
    """Shares of cases with an over-cut and with an under-cut."""
    n = len(pairs)
    over = sum(bool(set(p or []) - set(g)) for p, g in pairs)
    under = sum(p is None or bool(set(g) - set(p)) for p, g in pairs)
    return {"cases": n, "over": over / n if n else None, "under": under / n if n else None}


def cells(pairs, meta):
    """{(variant, 'after'|'before'): [(pred, gold)]} for the factorial cases with a cutoff."""
    out = {}
    for i, pg in pairs.items():
        variant, after = meta[i]
        out.setdefault((variant, "after" if after else "before"), []).append(pg)
    return dict(sorted(out.items()))


def factorial_meta(split, factorial=Path("data/processed/jtd-factorial")):
    meta = {}
    with (factorial / f"{split[2:]}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            meta[f"f:{c['case_id']}"] = (c["variant"], c["factors"]["factorial"]["after_cutoff"])
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--v2", type=Path, default=Path("data/processed/jtd-v2"))
    p.add_argument("--factorial", type=Path, default=Path("data/processed/jtd-factorial"),
                   help="the build the folders were scored on (eval-fresh: data/processed/jtd-factorial-s2027)")
    args = p.parse_args(argv)
    head = ["| run | split | cases with a cutoff | scope exact | id precision | id recall | unparsed | over-cut | "
            "under-cut | joint |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    by_cell = ["| run | split | cell | cases | scope exact | over-cut | under-cut |", "|---|---|---|---:|---:|---:|---:|"]
    for folder in args.folders:
        summary = json.loads((folder / "summary.json").read_text())
        pooled = {"IID": [], "OOD": []}
        for split, res in summary["splits"].items():
            if not (folder / split / "scopes.jsonl").exists():
                continue
            pairs = scopes(folder / split, V.load_inputs(split, args.v2, args.factorial), summary.get("tag"))
            if split.startswith(("v2-test", "f-test")):  # H15 is judged on the test splits only
                pooled["OOD" if "_ood_" in split else "IID"] += pairs.values()
            parts = {split: pairs}
            if not split.startswith(("v2-", "f-")):  # train/dev mix both sources: one row each as well
                parts.update({f"{split} ({src})": {i: v for i, v in pairs.items() if i.startswith(src + ":")}
                              for src in ("v2", "f")})
            for name, pp in parts.items():
                s, e = V.scope_score(list(pp.values())), cut_errors(list(pp.values()))
                joint = pct(res["joint"]) if name == split else ""
                head.append(f"| {folder.name} | {name} | {s['cases']} | {pct(s['exact'])} | {pct(s['precision'])} | "
                            f"{pct(s['recall'])} | {pct(s['unparsed'])} | {pct(e['over'])} | {pct(e['under'])} | {joint} |")
            if split.startswith("f-"):
                for (variant, when), cp in cells(pairs, factorial_meta(split, args.factorial)).items():
                    cs, ce = V.scope_score(cp), cut_errors(cp)
                    by_cell.append(f"| {folder.name} | {split} | {variant} {when} | {cs['cases']} | {pct(cs['exact'])} | "
                                   f"{pct(ce['over'])} | {pct(ce['under'])} |")
        for name, pp in pooled.items():
            s, e = V.scope_score(pp), cut_errors(pp)
            head.append(f"| {folder.name} | **{name} pooled** | {s['cases']} | {pct(s['exact'])} | {pct(s['precision'])} | "
                        f"{pct(s['recall'])} | {pct(s['unparsed'])} | {pct(e['over'])} | {pct(e['under'])} | |")
    print("\n".join(head + [""] + by_cell))


if __name__ == "__main__":
    main()

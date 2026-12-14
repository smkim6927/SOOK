"""Concrete SOOK-JTD examples for the paper, chosen by fixed rules from the built splits (CPU, seconds).

  python scripts/paper_examples.py [--pred EVAL_DIR ...] [--tokenizer Qwen/Qwen3-8B] [--out docs/paper-examples]

Every example traces to a case id and to the resolver's gold, so a reviewer can find it in the release
and re-derive it. Writes <out>/examples.md (prompt text, the four cells side by side, a step-by-step
derivation, shortcut answers, statistics) and <out>/examples.json (the chosen ids and records).

  figure family   2x2 family from f-test whose correction is logged after the cutoff (the leak case), no
                  deduction rule, ranked by `pick_family` (the leak changes D1, D1 decided, no clauses, short).
                  With --pred (sook.lm.evaluate folders, e.g.
                  experiments/runs/lm-Qwen3-8B/eval/cad+-s777), only families where every given run answers
                  C10 right and gives the leaked outputs in C11; the runs' answers are shown.
  apply family    the same ranking with the correction logged before the cutoff (it must be applied)
  twin pairs      v2 test_iid: a counterfactual pair with outputs that must change and outputs that must
                  stay (no clauses), and one whose compound clause decides the answer
  OOD             the shortest original case of each v2 held-out split, with what makes it held out
"""
import argparse
from collections import Counter
import copy
import json
from math import floor
from pathlib import Path
from statistics import mean

from benchmarks.joint_dependency.generator import HELDOUT_PAIRS
from benchmarks.joint_dependency.render import render
from benchmarks.joint_dependency.resolver import resolve
from evaluation import factorial as F
from sook.lm.data import example, instruction

V2, FAC = Path("data/processed/jtd-v2"), Path("data/processed/jtd-factorial")
OOD = ("test_ood_ops", "test_ood_depth", "test_ood_roles", "test_ood_time", "test_ood_arity")
SHORTCUT = {"latest_version": "always the latest version", "single_anchor": "one anchor event for every rule",
            "independent": "rules without their clauses", "as_of_now": "ignore the cutoff",
            "stale": "ignore corrections", "first_event": "only the first event"}


def read(path):
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def families(cases):
    out = {}
    for c in cases:
        out.setdefault(c["family_id"], {})[c["variant"]] = c
    return out


def show(value):
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))


def cell(value):
    """A table cell: a version id, or a decision as `label amount`."""
    if isinstance(value, (tuple, list)):
        value = {"label": value[0], "amount": value[1]}
    if isinstance(value, dict):
        return f"{value.get('label')} {'-' if value.get('amount') is None else value.get('amount')}"
    return "(none)" if value is None else str(value)


def plain(case):
    f = case["factors"]
    return f["exceptions"] == 0 and not f["penalty"] and f["rules"] <= 3 and f["events"] <= 6


def predictions(folders, split):
    runs = {}
    for d in folders:
        path = d / split / "predictions.jsonl"
        if path.exists():
            runs[d.name] = {r["case_id"]: r["prediction"] for r in read(path)}
    return runs


def pick_family(fams, after, runs):
    """The best family for the figure (see the module docstring), or None. Preferred, in order: the leak
    (after) or the correction (before) changes D1 under the cutoff, D1 is decided in C11, no clauses and
    small, the correction changes D1 without the cutoff, then the shortest text."""
    def rank(cells):
        c, fa = cells["C00"], cells["C00"]["factors"]["factorial"]
        if fa["after_cutoff"] != after or c["factors"]["penalty"]:
            return None
        for preds in runs.values():
            row = F.rows(list(cells.values()), preds)[0]
            if not row["C10"] or (after and row["leaked"][0] < max(1, row["leaked"][1])):
                return None
        g11 = F.gold_outputs(cells["C11"])
        other = F.leaked_outputs(cells["C11"]) if after else F.gold_outputs(cells["C10"])
        return (other["D1"] == g11["D1"], g11["D1"][0] == "insufficient", not plain(c), "D1" not in fa["revise_R"],
                len(cells["C11"]["nl"]["en"]))
    ranked = [(r, f) for f, cells in fams.items() if (r := rank(cells)) is not None]
    return fams[min(ranked)[1]] if ranked else None


def derivation(data, g):
    """An answer step by step, from the resolver's own record (anchors, versions, outcomes) of `data`."""
    cut = data["question"]["known_at"]
    events = {e["id"]: e for e in data["events"]}
    rules = {r["id"]: r for r in data["rules"]}
    lines = [f"- Records used: {'all' if cut is None else 'those logged on or before ' + cut}."]
    if cut is not None:
        for e in data["events"]:
            if e["recorded"] > cut and e["date"] is not None:
                lines.append(f"- {e['id']} is logged {e['recorded']}, after the cutoff: its date is unknown.")
    for c in data["corrections"]:
        used = cut is None or c["recorded"] <= cut
        lines.append(f"- {c['id']} (logged {c['recorded']}) sets the {c['field']} of {c['target']} to {c['value']}: "
                     + ("applied." if used else "logged after the cutoff, so it must be ignored."))
    for r in data["question"]["rules"]:
        rule, version = rules[r], g["versions"][r]
        anchor = g["anchors"].get(r)
        if version == "insufficient":
            lines.append(f"- {r} ({rule['kind']}) selects by {rule['anchor']}, whose date is unknown here: "
                         "insufficient.")
            continue
        value = next(v["value"] for v in rule["versions"] if v["id"] == version)
        usable = [v for v in rule["versions"] if v["effective_from"] <= anchor and (cut is None or v["promulgated"] <= cut)]
        start = max(usable, key=lambda v: v["effective_from"])["id"] if usable else None
        own = [v["clause"]["id"] for v in rule["versions"] if v["clause"]] + ([rule["lenity"]["id"]] if rule["lenity"] else [])
        applied = [x for x in g["fired"] if x in own]
        span = g.get("intervals", {}).get(version)
        span = f" (in force {span[0]} to {span[1] or 'open'})" if span else ""
        via = ""
        if start and start != version and applied:
            via = (f"{start} is in force, but {' and '.join(applied)} {'applies' if len(applied) == 1 else 'apply'}, "
                   "falling back to ")
        lines.append(f"- {r} ({rule['kind']}) selects by {rule['anchor']} on {anchor}: {via}{version}{span}, "
                     f"value {value}; outcome {g['outcomes'][r]}.")
    lines.append(f"- Clauses that applied: {', '.join(g['fired']) or 'none'}.")
    for d, formula in (("D1", d1_formula(data, g)), ("D2", d2_formula(data, g))):
        if d in g["decisions"]:
            v = g["decisions"][d]
            lines.append(f"- {d}: {formula + ' -> ' if formula else ''}{v['label']} "
                         f"{'(no amount)' if v['amount'] is None else format(v['amount'], ',')}.")
    return lines


def d2_formula(data, g):
    """D2 (deduction) from D1 and the deduction rate, or ''."""
    if "D2" not in g["decisions"]:
        return ""
    d1, d2 = g["decisions"]["D1"], g["decisions"]["D2"]
    rate = next((g["outcomes"][r["id"]] for r in data["rules"] if r["kind"] == "penalty"), None)
    if d1["label"] == "reject":
        text, want = "D1 rejects, so none with 0", ("none", 0)
    elif not isinstance(rate, int) or d1["amount"] is None:
        return ""
    elif rate >= 100:
        text, want = f"rate {rate} >= 100, so revoke D1's {d1['amount']:,}", ("revoke", d1["amount"])
    else:
        want = ("clawback", floor(d1["amount"] * rate / 100))
        text = f"{d1['amount']:,} x {rate} / 100 = {want[1]:,}"
    return text if want == (d2["label"], d2["amount"]) else ""


def d1_formula(data, g):
    """D1 from the rule outcomes as arithmetic, or '' when it is not that simple (it must match gold)."""
    kinds = {r["id"]: r["kind"] for r in data["rules"]}
    out = {r: g["outcomes"][r] for r in data["question"]["rules"] if kinds[r] != "penalty"}  # D1 does not read it
    failed = [r for r in out if kinds[r] == "gate" and out[r] is False]
    if failed:  # one failed condition already rejects, whatever is unknown
        text = f"{', '.join(failed)} does not hold, so reject with 0"
        return text if g["decisions"]["D1"]["label"] == "reject" else ""
    if any(v == "insufficient" for v in out.values()):
        return ""
    rate = next((out[r] for r in out if kinds[r] == "rate"), 100)
    cap = next((out[r] for r in out if kinds[r] == "cap"), None)
    base = data["facts"]["base"]
    amount = floor(base * rate / 100)
    text = f"{base:,} x {rate} / 100 = {amount:,}"
    label = "grant"
    if cap is not None and cap < amount:
        text, amount, label = text + f", above the bound {cap:,}", cap, "grant_capped"
    d1 = g["decisions"]["D1"]
    return text if (label, amount) == (d1["label"], d1["amount"]) else ""


def differing_lines(a, b):
    la, lb = a["nl"]["en"].splitlines(), b["nl"]["en"].splitlines()
    return [(x, y) for x, y in zip(la, lb) if x != y]


def family_section(title, cells, runs):
    c11 = cells["C11"]
    fa = c11["factors"]["factorial"]
    md = [f"## {title}", "", f"Family `{c11['family_id']}` ({c11['split']}, level {c11['level']}). Corrected event "
          f"{fa['event']} ({fa['from']} -> {fa['to']}), hidden event {fa['late']}, cutoff {fa['cutoff']}, "
          f"correction logged {fa['correction_recorded']}.", "",
          "### Case file (C11, as the model sees it after the instructions)", "", "```", c11["nl"]["en"], "```", "",
          "### The four cells differ only in these lines", "", "| cell | Corrections line | Query line |", "|---|---|---|"]
    for name in F.CELLS:
        lines = cells[name]["nl"]["en"].splitlines()
        corr = next((x for x in lines if x.startswith("C1 (")), "")
        query = next((x for x in lines if x.startswith("Use ")), "")
        md.append(f"| {name} | `{corr}` | `{query}` |")
    md += ["", "### Gold answers", "", "| cell | " + " | ".join(example(c11, "f")["fields"]) + " |",
           "|---|" + "---|" * len(example(c11, "f")["fields"])]
    for name in F.CELLS:
        ans = example(cells[name], "f")["answer"]
        vals = [cell(ans["versions"].get(f) or ans["decisions"].get(f)) for f in example(c11, "f")["fields"]]
        md.append(f"| {name} | " + " | ".join(vals) + " |")
    if fa["after_cutoff"]:
        leak = F.leaked_outputs(c11)
        vals = [cell(leak[f]) for f in example(c11, "f")["fields"]]
        md.append("| C11 if C1 were used (leak) | " + " | ".join(vals) + " |")
    for run, preds in runs.items():
        for name in ("C10", "C11"):
            p = preds.get(cells[name]["case_id"]) or {}
            vals = [cell((p.get("versions") or {}).get(f) or (p.get("decisions") or {}).get(f))
                    for f in example(c11, "f")["fields"]]
            md.append(f"| {name}, model `{run}` | " + " | ".join(vals) + " |")
    for name in ("C10", "C11"):
        md += ["", f"### Derivation of {name}", ""] + derivation(cells[name]["input"], cells[name]["gold"])
    if fa["after_cutoff"]:
        data = copy.deepcopy(c11["input"])
        data["corrections"][0]["recorded"] = data["question"]["known_at"]  # as if it had been logged in time
        c = c11["input"]["corrections"][0]
        md += ["", "### What a model that uses C1 computes on C11 (the leak)", "",
               f"- C1 is logged {c['recorded']}, after the cutoff, but suppose it is used: {c['target']} on {c['value']}."]
        md += [x for x in derivation(data, resolve(data, data["question"]["known_at"]))
               if not x.startswith(("- Records used", "- C1 ("))]
    neg = example(c11, "f")["negatives"]
    if neg:
        md += ["", "### Shortcut answers on C11 (only the outputs they get wrong)", ""]
        md += [f"- {SHORTCUT.get(n['method'], n['method'])}: `{show(n['outputs'])}`" for n in neg]
    for lang in ("en", "ko"):
        try:
            text = render(c11["input"], lang, "seen")
        except ValueError:
            continue
        md += ["", f"### The same C11 in the administrative phrasebook ({lang}, illustration only; models see the "
               "neutral text above)", "", "```", text, "```"]
    return md


def twin_section(title, orig, twin):
    e = twin["edit"]
    md = [f"## {title}", "", f"Pair `{orig['case_id']}` / `{twin['case_id']}` (level {orig['level']}). Edit: "
          f"{e['event']} moves {e['from']} -> {e['to']}. Must change: {', '.join(e['must_change']) or 'none'}; "
          f"must stay: {', '.join(e['must_stay']) or 'none'}.", "", "```", orig["nl"]["en"], "```", "",
          "Lines that differ in the twin:", ""]
    md += [f"- `{a}` -> `{b}`" for a, b in differing_lines(orig, twin)]
    md += ["", f"- Gold (original): `{show(example(orig, 'v2')['answer'])}`",
           f"- Gold (twin): `{show(example(twin, 'v2')['answer'])}`", "", "Derivation (original):", ""]
    md += derivation(orig["input"], orig["gold"]) + ["", "Derivation (twin):", ""] + derivation(twin["input"], twin["gold"])
    return md


def held_out(split, case):
    f = case["factors"]
    return {"test_ood_ops": f"operators {f['ops']} together (in distribution: at most one operator other than all)",
            "test_ood_depth": f"exemption dependency depth {f['depth']} (in distribution <= 2)",
            "test_ood_roles": "rule-anchor pairs " + ", ".join(p for p in f["pairings"] if tuple(p.split(':')) in HELDOUT_PAIRS)
                              + " (never in train, dev or test_iid)",
            "test_ood_time": f"dates from {f['epoch']} (in distribution from 2019)",
            "test_ood_arity": f"interaction order k = {f['order']} (in distribution k <= 4)"}[split]


def stats(rows, tok=None):
    f = [c["factors"] for c in rows]
    d1 = Counter(c["gold"]["decisions"]["D1"]["label"] for c in rows)
    outs = [v for c in rows for v in list(c["gold"]["versions"].values()) + [d["label"] for d in c["gold"]["decisions"].values()]]
    prompts = [example(c, "x")["prompt"] for c in rows]
    out = {"cases": len(rows), "families": len({c["family_id"] for c in rows}),
           "events": mean(x["events"] for x in f), "distractors": mean(x["distractors"] for x in f),
           "rules": mean(x["rules"] for x in f), "versions per rule": mean(x["versions"] for x in f),
           "clauses": mean(x["exceptions"] for x in f), "unknown date %": 100 * mean(x["missing"] > 0 for x in f),
           "insufficient outputs %": 100 * mean(o == "insufficient" for o in outs),
           "D1 %": {k: round(100 * v / len(rows), 1) for k, v in sorted(d1.items())},
           "prompt words": mean(len(p.split()) for p in prompts)}
    if tok is not None:
        out["prompt tokens"] = mean(len(tok.encode(p, add_special_tokens=False)) for p in prompts)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", type=Path, nargs="*", default=[], help="sook.lm.evaluate output folders")
    p.add_argument("--tokenizer", help="count prompt tokens with this tokenizer (needs transformers)")
    p.add_argument("--out", type=Path, default=Path("docs/paper-examples"))
    args = p.parse_args(argv)
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)

    fams = families(read(FAC / "test.jsonl"))
    runs = predictions(args.pred, "f-test")
    fig = pick_family(fams, True, runs)
    if fig is None and runs:
        print("no family where every given run leaks; choosing without predictions")
        runs, fig = {}, pick_family(fams, True, {})
    apply_ = pick_family(fams, False, {})

    iid = families(read(V2 / "test_iid.jsonl"))
    pairs = [(c["original"], c["counterfactual"]) for c in iid.values() if "counterfactual" in c]
    def twin_rank(x):  # several rules, a rule that must stay, D1 that must change, then short
        e = x[1]["edit"]
        return (x[0]["factors"]["rules"] < 2, not any(f.startswith("R") for f in e["must_stay"]),
                "D1" not in e["must_change"], len(x[0]["nl"]["en"]))
    plain_pair = min((x for x in pairs if plain(x[0]) and x[1]["edit"]["must_change"]), key=twin_rank)
    clause_pair = min((x for x in pairs if x[0]["factors"]["compound_op"] in ("any", "none") and not x[0]["factors"]["penalty"]
                       and set(x[0]["gold"]["fired"]) != set(x[1]["gold"]["fired"]) and x[0]["factors"]["rules"] <= 3),
                      key=twin_rank)  # the moved event flips whether the compound clause applies

    md = ["# SOOK-JTD examples for the paper (generated by scripts/paper_examples.py; do not edit by hand)", "",
          "Every example is a released case; ids locate it in data/processed. Gold comes from the resolver and is "
          "re-derived by the independent checker at build time.", ""]
    md += family_section("Figure family: correction logged after the cutoff (leak)", fig, runs) + [""]
    md += family_section("Appendix family: correction logged before the cutoff (apply)", apply_, {}) + [""]
    md += twin_section("Twin pair: outputs that must change and outputs that must stay", *plain_pair) + [""]
    md += twin_section(f"Twin pair with a compound clause ({clause_pair[0]['factors']['compound_op']})", *clause_pair) + [""]
    chosen = {"figure": fig["C11"]["family_id"], "apply": apply_["C11"]["family_id"],
              "twin": plain_pair[0]["case_id"], "twin_clause": clause_pair[0]["case_id"], "ood": {}}
    md += ["## Held-out structure: one case per OOD split", ""]
    for split in OOD:
        case = min((c for c in read(V2 / f"{split}.jsonl") if c["variant"] == "original"), key=lambda c: len(c["nl"]["en"]))
        chosen["ood"][split] = case["case_id"]
        md += [f"### {split}: {held_out(split, case)}", "", f"`{case['case_id']}`", "", "```", case["nl"]["en"], "```", "",
               f"Gold: `{show(example(case, 'v2')['answer'])}`", ""] + derivation(case["input"], case["gold"]) + [""]

    table = {}
    for name, folder, splits in (("v2", V2, ("train", "dev", "test_iid") + OOD),
                                 ("f", FAC, ("train", "dev", "test") + OOD)):
        for s in splits:
            table[f"{name}-{s}"] = stats(read(folder / f"{s}.jsonl"), tok)
    cols = ["cases", "families", "events", "distractors", "rules", "versions per rule", "clauses", "unknown date %",
            "insufficient outputs %", "prompt words"] + (["prompt tokens"] if tok else [])
    md += ["## Statistics", "", "Means per case. events include distractors (read by no rule); clauses: transitional, "
           "exemption and lenity clauses; unknown date: cases with at least one event whose date is not given; "
           f"prompt words include the fixed instructions ({len(instruction().split())} words).", "",
           "| split | " + " | ".join(cols) + " | D1 labels % |", "|---|" + "---:|" * len(cols) + "---|"]
    for s, r in table.items():
        md.append(f"| {s} | " + " | ".join(f"{r[c]:.1f}" if isinstance(r[c], float) else str(r[c]) for c in cols)
                  + f" | {', '.join(f'{k} {v}' for k, v in r['D1 %'].items())} |")
    full = example(fig["C11"], "f")
    md += ["", "## Full prompt of the figure case (C11) and its target", "", "```", full["prompt"], "```", "",
           f"Target: `{show(full['answer'])}`", ""]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "examples.md").write_text("\n".join(md), encoding="utf-8")
    records = {"chosen": chosen, "statistics": table, "predictions_from": sorted(runs),
               "figure_family": {k: v for k, v in fig.items()}, "apply_family": {k: v for k, v in apply_.items()}}
    (args.out / "examples.json").write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}/examples.md and examples.json; chosen: {show(chosen)}")


if __name__ == "__main__":
    main()

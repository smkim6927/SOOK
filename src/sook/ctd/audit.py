"""Leakage audit: what a CTD model reads must not change when hidden or gold-only parts of a case change.

  python -m sook.ctd.audit --data data/processed/jtd-v2 [--splits dev test_iid ...] [--limit N]

Future information (visibility as_known; cases whose question has a cutoff). Each edit changes only
what is not yet known at the cutoff:
  event       an event logged after the cutoff gets another date (and its line says so)
  version     a version issued after the cutoff is added to an asked rule; one already there is removed
  exemption   a version issued after the cutoff gets an exemption clause naming another rule
  reference   an exemption clause of a version issued after the cutoff names another rule
  correction  a correction logged after the cutoff changes a visible event's date
Gold: gold answers, acceptable versions, decisions, evidence, anchors, factors, counterfactual edit
and contrast, level, held-out tags and the case, family and split names are replaced.

For every edit the audit compares everything `observe` returns (candidates, items, roles, operators,
numbers, texts, dependency levels and references) and, with a small randomly initialised reasoner,
the logits and the decoded predictions. `changed` must be 0 for every row. `edit visible in "all"`
counts edits that do change the view with visibility "all" (every record readable): it shows that
the edit touched something a model would read if the record were known, so the check is not empty.
"""
import argparse
import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import torch

from sook.ctd.data import Example, item_texts, load_examples, observe, targets

EDITS = ("event", "version", "exemption", "reference", "correction")


def view(observed):
    """Everything a model reads of a case, as plain data."""
    return {"rules": observed.rules, "level": observed.level, "refs": observed.refs, "texts": observed.texts,
            "gate": observed.gate, "decisions": observed.decisions, "lenity": observed.lenity_rules,
            "groups": {r: [(c.version, c.passes, [(i.key, i.role, i.op, i.numeric, i.ref_rule) for i in c.items])
                           for c in g] for r, g in observed.groups.items()}}


def _later(day, days=40):
    from datetime import date, timedelta
    return (date.fromisoformat(day) + timedelta(days=days)).isoformat()


def _read_events(data):
    """Events the asked rules refer to (anchors, clause events, lenity events), in rule order."""
    rules = {r["id"]: r for r in data["rules"]}
    out = []
    for rid in data["question"]["rules"]:
        r = rules[rid]
        out.append(r["anchor"])
        out += [e for v in r["versions"] if v["clause"] and v["clause"]["type"] == "transitional"
                for e in v["clause"]["events"]]
        if r["lenity"]:
            out.append(r["lenity"]["event"])
    return list(dict.fromkeys(out))


def future_edits(case, lang="en"):
    """{edit name: (edited input, edited record texts)} for the edits that apply to `case`. Edits
    prefer records an asked rule refers to, so they would matter if the record were known."""
    data, texts = case["input"], item_texts(case["nl"][lang])
    cut = data["question"]["known_at"]
    if cut is None:
        return {}
    out = {}
    asked = data["question"]["rules"]
    read = _read_events(data)
    rank = lambda e: (e["id"] not in read, read.index(e["id"]) if e["id"] in read else 0)  # noqa: E731
    late_events = sorted((e for e in data["events"] if e["recorded"] > cut and e["date"]), key=rank)
    if late_events:
        d, t = copy.deepcopy(data), dict(texts)
        e = next(x for x in d["events"] if x["id"] == late_events[0]["id"])
        old, e["date"] = e["date"], _later(e["date"], 123)
        t[e["id"]] = t.get(e["id"], e["id"]).replace(old, e["date"])
        out["event"] = (d, t)
    d, t = copy.deepcopy(data), dict(texts)
    rule = next(r for r in d["rules"] if r["id"] == asked[0])
    hidden = [v for r in d["rules"] for v in r["versions"] if v["promulgated"] > cut]
    if hidden:  # remove one version issued after the cutoff ...
        gone = hidden[0]
        for r in d["rules"]:
            r["versions"] = [v for v in r["versions"] if v["id"] != gone["id"]]
        t.pop(gone["id"], None)
    new = {"id": f"{rule['id']}.v98", "promulgated": _later(cut, 30), "effective_from": cut, "value": 1,
           "clause": None}                     # ... and add one (retroactive: effective at the cutoff)
    rule["versions"].append(new)
    t[new["id"]] = f"{new['id']}: effective {cut}, issued {new['promulgated']}, value 1"
    out["version"] = (d, t)
    other = next((r["id"] for r in data["rules"] if r["id"] != rule["id"]), rule["id"])
    d, t = copy.deepcopy(out["version"][0]), dict(out["version"][1])
    added = next(v for r in d["rules"] for v in r["versions"] if v["id"] == new["id"])
    added["clause"] = {"id": "X98", "type": "exemption", "rule": other}
    t["X98"] = f"X98: fall back to the previous version if the condition of {other} holds"
    out["exemption"] = (d, t)
    exempt = [v for r in data["rules"] for v in r["versions"] if v["promulgated"] > cut and v["clause"]
              and v["clause"]["type"] == "exemption"]
    if exempt:
        d, t = copy.deepcopy(data), dict(texts)
        v = next(x for r in d["rules"] for x in r["versions"] if x["id"] == exempt[0]["id"])
        owner = v["id"].split(".")[0]
        names = [r["id"] for r in d["rules"] if r["id"] not in (owner, v["clause"]["rule"])]
        v["clause"]["rule"] = names[0] if names else owner
        out["reference"] = (d, t)
    dated = sorted((e for e in data["events"] if e["recorded"] <= cut and e["date"]), key=rank)
    if dated:
        d, t = copy.deepcopy(data), dict(texts)
        fix = {"id": "C98", "recorded": _later(cut, 15), "target": dated[0]["id"], "field": "date",
               "value": _later(dated[0]["date"], 200)}
        d["corrections"].append(fix)
        t["C98"] = f"C98 (logged {fix['recorded']}): date of {fix['target']} := {fix['value']}"
        out["correction"] = (d, t)
    return out


def poison_gold(case):
    """`case` with every gold-only and metadata field replaced (input and text unchanged)."""
    bad = copy.deepcopy(case)
    gold = bad["gold"]
    for rid in gold.get("versions", {}):
        gold["versions"][rid] = "R9.v9"
    gold["acceptable_versions"] = [{rid: "R9.v9" for rid in gold.get("versions", {})}]
    flipped = {"D1": "reject", "D2": "revoke"}
    gold["decisions"] = {d: {"label": flipped.get(d, "reject"), "amount": -1} for d in gold.get("decisions", {})}
    gold["outcomes"], gold["intervals"], gold["fired"] = {}, {}, ["X99"]
    gold["evidence"], gold["anchors"] = ["E99"], {rid: "1900-01-01" for rid in gold.get("anchors", {})}
    gold["propagation"], gold["constraints"] = {"C99": ["R9"]}, []
    bad.update(case_id=case["case_id"], family_id="family-poisoned", split="poisoned", level="L9",
               factors={"order": 99, "compound": "fires"}, edit={"must_change": ["R1"]}, contrast="poisoned",
               heldout=["poisoned"], variant="counterfactual")
    return bad


class Probe:
    """A small random reasoner (hash encoder) for comparing logits and predictions."""

    def __init__(self):
        from sook.ctd.encoder import EmbeddingCache, HashEncoder
        from sook.ctd.model import CTDModel
        from sook.ctd.train import smoke_config
        torch.manual_seed(0)
        self.cache = EmbeddingCache(HashEncoder(64), tempfile.mkdtemp())
        config = replace(smoke_config(latent=16, rank=4, encoder_dim=64, dropout=0.0), interaction="higher_order")
        self.model = CTDModel(64, config).eval()

    @torch.no_grad()
    def __call__(self, example):
        from sook.ctd.model import collate
        from sook.ctd.reasoner import decode
        batch = collate([example], self.cache)
        out = self.model(batch)
        pred = decode(batch, out)[0]
        return out["logits"], {k: pred[k] for k in ("versions", "neural_decisions", "evidence")}


def same(a, b):
    (la, pa), (lb, pb) = a, b
    return la.shape == lb.shape and torch.equal(la, lb) and pa == pb


def audit(cases, lang="en", probe=None):
    """{edit: {"cases": applicable, "changed": inputs or outputs that changed, "visible_in_all": ...}}."""
    probe = probe or Probe()
    out = {name: {"cases": 0, "changed": 0, "visible_in_all": 0, "examples": []} for name in (*EDITS, "gold")}
    for case in cases:
        texts = item_texts(case["nl"][lang])
        base = observe(case["input"], texts)
        base_view = view(base)
        base_out = probe(load_examples([case], lang=lang)[0])
        base_all = None
        for name, (data, edited) in future_edits(case, lang).items():
            row = out[name]
            row["cases"] += 1
            try:
                changed = view(observe(data, edited)) != base_view
            except ValueError:          # e.g. a hidden reference that forms a cycle breaks the featuriser
                changed = True
            if not changed:
                seen = observe(data, edited)
                mine = Example(case["case_id"], case["family_id"], case["split"], seen, targets(case, seen))
                changed = not same(probe(mine), base_out)
            if changed:
                row["changed"] += 1
                if len(row["examples"]) < 5:
                    row["examples"].append(case["case_id"])
            try:
                if base_all is None:
                    base_all = view(observe(case["input"], texts, "all"))
                row["visible_in_all"] += view(observe(data, edited, "all")) != base_all
            except ValueError:
                row["visible_in_all"] += 1
        row = out["gold"]
        row["cases"] += 1
        bad = poison_gold(case)
        ex = load_examples([case], lang=lang)[0]
        mine = load_examples([bad], lang=lang)[0]
        changed = view(mine.observed) != base_view or not same(probe(mine), base_out)
        row["visible_in_all"] += mine.target != ex.target   # the targets do change
        if changed:
            row["changed"] += 1
            if len(row["examples"]) < 5:
                row["examples"].append(case["case_id"])
    return out


def table(results):
    lines = ["| edit | cases | changed | edit visible in \"all\" (gold: targets changed) | first changed cases |",
             "|---|---|---|---|---|"]
    for name, row in results.items():
        lines.append(f"| {name} | {row['cases']} | {row['changed']} | {row['visible_in_all']} | "
                     f"{', '.join(row['examples']) or '-'} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/processed/jtd-v2")
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "calibration", "test_iid", "test_ood_ops",
                                                        "test_ood_depth", "test_ood_roles", "test_ood_time",
                                                        "test_ood_arity"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--lang", default="en")
    args = parser.parse_args(argv)
    probe, total = Probe(), {}
    for split in args.splits:
        lines = (Path(args.data) / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        cases = [json.loads(line) for line in lines if line.strip()]
        cases = cases[:args.limit] if args.limit else cases
        result = audit(cases, args.lang, probe)
        print(f"## {split} ({len(cases)} cases)\n\n{table(result)}\n", flush=True)
        for name, row in result.items():
            agg = total.setdefault(name, {"cases": 0, "changed": 0, "visible_in_all": 0, "examples": []})
            for k in ("cases", "changed", "visible_in_all"):
                agg[k] += row[k]
            agg["examples"] = (agg["examples"] + row["examples"])[:5]
    print(f"## all splits\n\n{table(total)}")


if __name__ == "__main__":
    main()

"""Training and evaluation examples for LM training on SOOK-JTD (release v2 text and the 2x2 factorial).

  python -m sook.lm.data [--v2 data/processed/jtd-v2] [--factorial data/processed/jtd-factorial] \
      [--output data/processed/lm]

Every method sees the same prompt (`instruction()` + the case text). Targets differ by method:

  answer   {"versions": ..., "decisions": ...}                              every baseline
  impact   {"impact": {"C1": [...], "cutoff": [...]}, "versions": ..., ...}   SIR's text supervision

`impact` holds, for each correction usable under the query, the outputs it changes (the resolver's
propagation) and, under a cutoff, the outputs the cutoff changes (all records vs records up to the
cutoff). The impact head is trained on the same sets per output: [changed by a correction, changed by
the cutoff].

Pairs (same family, a single intervention): v2 twins (one event date moved; `T1`), and the factorial's
R pairs (correction value; C00/C01, C10/C11) and T pairs (cutoff; C00/C10, C01/C11). Each pair lists the
outputs that must change (`change`) and must stay (`stay`).

Negatives for preservation: the diagnostic shortcut baselines (baselines/jtd_baselines.py, each ignores
one part of the rule) applied to the case; a negative keeps the gold answer everywhere except the outputs
a shortcut gets wrong, so it contrasts only those outputs.

Files: {split}.jsonl (examples), pairs-{split}.jsonl, manifest.json. Splits: train, dev (v2 train/dev plus
the factorial's), and every test split of both, prefixed `v2-` or `f-` (`v2-test_iid`, `f-test_ood_depth`).
`train` examples carry `one_per_family` (B0 keeps v2 originals and one factorial cell per family).
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random

from baselines.jtd_baselines import METHODS, predict
from benchmarks.joint_dependency.render import INSTRUCTIONS_NEUTRAL
from benchmarks.joint_dependency.resolver import key, outputs, resolve

SHORTCUTS = tuple(m for m in METHODS if m != "oracle")
IMPACT_RULE = {
    "en": ('8. Impact: for each listed correction, the rule ids and outcome ids whose result differs between what '
           'was known the day before the correction was logged and what was known on that day; if the query gives a '
           'cutoff, under "cutoff" the rule ids and outcome ids whose result would differ if all records were used.\n'
           'Answer with one JSON object: {"impact": {"C1": ["R2", "D1"], "cutoff": ["R1"]}, "versions": '
           '{"R1": "R1.v2" or "insufficient"}, "decisions": {"D1": {"label": "...", "amount": 1200}}}. '
           '"impact" may be left out.'),
}
V2_SPLITS = ("train", "dev", "test_iid", "test_ood_ops", "test_ood_depth", "test_ood_roles", "test_ood_time",
             "test_ood_arity")
F_SPLITS = ("train", "dev", "test", "test_ood_depth", "test_ood_ops", "test_ood_roles", "test_ood_time",
            "test_ood_arity")


def instruction(lang="en"):
    """Rules 1-7 of the neutral instructions (shared with jtd_llm) and the impact rule with the answer schema."""
    head = INSTRUCTIONS_NEUTRAL[lang].split("\n8. ")[0]
    return head + "\n" + IMPACT_RULE[lang]


def fields(case):
    """Output ids in answer order: the queried rules, then the decisions."""
    gold = case["gold"]
    return sorted(gold["versions"], key=key) + sorted(gold["decisions"], key=key)


def gold_outputs(case):
    return outputs(resolve(case["input"], case["input"]["question"]["known_at"]))


def impact(case):
    data, gold = case["input"], case["gold"]
    out = {c: sorted(v, key=key) for c, v in sorted(gold["propagation"].items(), key=lambda x: key(x[0]))}
    cut = data["question"]["known_at"]
    if cut is not None:
        everything, known = outputs(resolve(data, None)), outputs(resolve(data, cut))
        out["cutoff"] = sorted((k for k in known if known[k] != everything[k]), key=key)
    return out


def answer(case, override=None):
    """The answer object; `override` maps output ids to resolver-output values to put in place of gold."""
    override = override or {}
    gold = case["gold"]
    versions = {r: override.get(r, gold["versions"][r]) for r in sorted(gold["versions"], key=key)}
    decisions = {}
    for d in sorted(gold["decisions"], key=key):
        label, amount = override.get(d, (gold["decisions"][d]["label"], gold["decisions"][d]["amount"]))
        decisions[d] = {"label": label, "amount": amount}
    return {"versions": versions, "decisions": decisions}


def render(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))


def labels(case, imp):
    by_corr = {f for k, v in imp.items() if k != "cutoff" for f in v}
    by_cut = set(imp.get("cutoff", ()))
    return {f: [int(f in by_corr), int(f in by_cut)] for f in fields(case)}


def negatives(case):
    """Shortcut predictions as {method, outputs (only where wrong)}; identical wrong sets are kept once."""
    gold = gold_outputs(case)
    seen, out = set(), []
    for m in SHORTCUTS:
        pred = predict(case, m)
        got = {**pred["versions"], **{d: (v["label"], v["amount"]) for d, v in pred["decisions"].items()}}
        wrong = {f: got[f] for f in gold if f in got and got[f] != gold[f]}
        sig = json.dumps(sorted(wrong.items()), default=str)
        if wrong and sig not in seen:
            seen.add(sig)
            out.append({"method": m, "outputs": {f: list(v) if isinstance(v, tuple) else v for f, v in wrong.items()}})
    return out


def example(case, source, lang="en"):
    imp = impact(case)
    return {"id": f"{source}:{case['case_id']}", "case_id": case["case_id"], "family": f"{source}:{case['family_id']}",
            "source": source, "variant": case["variant"], "level": case["level"],
            "prompt": instruction(lang) + "\n\n" + case["nl"][lang], "answer": answer(case), "impact": imp,
            "fields": fields(case), "labels": labels(case, imp), "gold": {f: list(v) if isinstance(v, tuple) else v
                                                                          for f, v in gold_outputs(case).items()},
            "negatives": negatives(case), "factorial": case["factors"].get("factorial")}


def pairs_v2(cases, source):
    by = {c["case_id"]: c for c in cases}
    out = []
    for c in cases:
        if c["variant"] == "counterfactual" and c["contrast"] in by:
            out.append({"a": f"{source}:{c['contrast']}", "b": f"{source}:{c['case_id']}", "kind": "T1",
                        "family": f"{source}:{c['family_id']}", "change": c["edit"]["must_change"],
                        "stay": c["edit"]["must_stay"]})
    return out


def pairs_factorial(cases, source):
    by = {}
    for c in cases:
        by.setdefault(c["family_id"], {})[c["variant"]] = c
    out = []
    for fam, cells in by.items():
        for a, b, kind in (("C00", "C01", "R"), ("C10", "C11", "R"), ("C00", "C10", "T"), ("C01", "C11", "T")):
            ga, gb = gold_outputs(cells[a]), gold_outputs(cells[b])
            change = sorted((f for f in ga if ga[f] != gb[f]), key=key)
            out.append({"a": f"{source}:{cells[a]['case_id']}", "b": f"{source}:{cells[b]['case_id']}", "kind": kind,
                        "family": f"{source}:{fam}", "change": change,
                        "stay": sorted((f for f in ga if f not in change), key=key)})
    return out


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build(v2, fac, output, lang="en", seed=911, only=None):
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"files": {}, "counts": {}, "instruction_sha": hashlib.sha256(instruction(lang).encode()).hexdigest()[:12]}
    plan = {"train": [("v2", "train"), ("f", "train")], "dev": [("v2", "dev"), ("f", "dev")]}
    plan.update({f"v2-{s}": [("v2", s)] for s in V2_SPLITS if s.startswith("test")})
    plan.update({f"f-{s}": [("f", s)] for s in F_SPLITS if s.startswith("test")})
    rng = Random(f"lm/{seed}/b0")
    if only:  # e.g. the f- test splits of a fresh factorial build
        plan = {k: v for k, v in plan.items() if k in only}
    for name, parts in plan.items():
        examples, pairs = [], []
        for source, split in parts:
            cases = read((v2 if source == "v2" else fac) / f"{split}.jsonl")
            keep = set()
            if source == "v2":
                keep = {c["case_id"] for c in cases if c["variant"] == "original"}
                pairs += pairs_v2(cases, source)
            else:
                fams = sorted({c["family_id"] for c in cases})
                pick = {f: rng.choice(("C00", "C01", "C10", "C11")) for f in fams}
                keep = {c["case_id"] for c in cases if c["variant"] == pick[c["family_id"]]}
                pairs += pairs_factorial(cases, source)
            for c in cases:
                ex = example(c, source, lang)
                ex["one_per_family"] = c["case_id"] in keep
                examples.append(ex)
        for stem, rows in ((name, examples), (f"pairs-{name}", pairs)):
            text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            (output / f"{stem}.jsonl").write_text(text, encoding="utf-8")
            manifest["files"][f"{stem}.jsonl"] = hashlib.sha256(text.encode()).hexdigest()
        manifest["counts"][name] = {"examples": len(examples), "pairs": len(pairs),
                                    "pivotal": sum(bool(p["change"]) for p in pairs),
                                    "kinds": dict(Counter(p["kind"] for p in pairs)),
                                    "with_negatives": sum(bool(e["negatives"]) for e in examples)}
        print(name, manifest["counts"][name], flush=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--v2", type=Path, default=Path("data/processed/jtd-v2"))
    p.add_argument("--factorial", type=Path, default=Path("data/processed/jtd-factorial"))
    p.add_argument("--output", type=Path, default=Path("data/processed/lm"))
    p.add_argument("--only", nargs="+", help="build only these splits (names as written, e.g. f-test)")
    args = p.parse_args(argv)
    build(args.v2, args.factorial, args.output, only=args.only)


if __name__ == "__main__":
    main()

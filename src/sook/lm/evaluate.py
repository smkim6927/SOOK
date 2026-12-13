"""Evaluate a trained adapter (or the base model) on SOOK-JTD with the training prompt; tabulate runs.

  python -m sook.lm.evaluate --adapter RUNS/sir-s777/adapter --output EVAL/sir-s777 [--splits ...] [--limit N]
  python -m sook.lm.evaluate --output EVAL/base-8b                      # the base model, same prompt
  python -m sook.lm.evaluate --report EVAL/*                            # markdown table
  python -m sook.lm.evaluate --rescore EVAL/*                           # re-score from cached replies (no GPU)

Greedy decoding (vLLM with the LoRA adapter, or transformers). Per split (data/processed/lm/<split>.jsonl):

  joint      every queried rule version and outcome right (field: share of outputs right)
  pairs      over the split's pairs of worlds: TCC (both worlds joint-right), revise (outputs that must
             change, right in both worlds), preserve (outputs that must stay, right in both worlds), PIR
             (pivotal pairs whose prediction does not change on the outputs that must), NSR (null pairs
             whose prediction changes anywhere)
  factorial  f-* splits: error per cell, interaction, revise/preserve, leakage (evaluation/factorial.py)
  impact     when the reply has "impact": exact match of each impact set
Writes <output>/<split>/{replies,predictions}.jsonl and metrics.json, and <output>/summary.json.
"""
import argparse
import hashlib
import json
from pathlib import Path

from evaluation import factorial as F
from evaluation.jtd_llm import answer, last_json
from sook.tracking import progress

SPLITS = ("v2-test_iid", "v2-test_ood_ops", "v2-test_ood_depth", "v2-test_ood_roles", "v2-test_ood_time",
          "v2-test_ood_arity", "f-test", "f-test_ood_depth", "f-test_ood_ops", "f-test_ood_roles", "f-test_ood_time",
          "f-test_ood_arity")


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def outputs_of(obj):
    pred = answer(obj)
    out = dict(pred["versions"])
    for d, v in pred["decisions"].items():
        out[d] = [v.get("label"), v.get("amount")]
    return out


def score_split(examples, pairs, preds):
    """Metrics of one split from {example id: parsed reply object or None}."""
    got = {e["id"]: outputs_of(preds.get(e["id"])) for e in examples}
    right = {e["id"]: {f: got[e["id"]].get(f) == e["gold"][f] for f in e["gold"]} for e in examples}
    joint = {i: all(r.values()) for i, r in right.items()}
    res = {"n": len(examples), "joint": sum(joint.values()) / len(joint),
           "field": sum(sum(r.values()) for r in right.values()) / sum(len(r) for r in right.values()),
           "unparsed": sum(preds.get(e["id"]) is None for e in examples)}
    tcc, rev, pres, pir, nsr = [], [0, 0], [0, 0], [], []
    for p in pairs:
        a, b = p["a"], p["b"]
        if a not in got or b not in got:
            continue
        tcc.append(joint[a] and joint[b])
        for f in p["change"]:
            rev[0] += right[a][f] and right[b][f]
            rev[1] += 1
        for f in p["stay"]:
            pres[0] += right[a][f] and right[b][f]
            pres[1] += 1
        if p["change"]:
            pir.append(all(got[a].get(f) == got[b].get(f) for f in p["change"]))
        else:
            nsr.append(any(got[a].get(f) != got[b].get(f) for f in p["stay"]))
    rate = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    res.update(pairs=len(tcc), tcc=rate(tcc), revise=rev[0] / rev[1] if rev[1] else None,
               preserve=pres[0] / pres[1] if pres[1] else None, pir=rate(pir), nsr=rate(nsr))
    hits = [obj.get("impact") == e["impact"] for e in examples if isinstance(obj := preds.get(e["id"]), dict) and "impact" in obj]
    res["impact_exact"] = rate(hits)
    res["impact_given"] = len(hits)
    return res


def run(args, generate=None):
    args.output.mkdir(parents=True, exist_ok=True)
    tag = json.dumps([args.model, args.revision, str(args.adapter) if args.adapter else None, args.max_new_tokens])
    summary = {"model": args.model, "adapter": str(args.adapter) if args.adapter else None, "splits": {}}
    for split in args.splits:
        examples = read(args.data / f"{split}.jsonl")
        if args.limit:
            fams = sorted({e["family"] for e in examples})[:args.limit]
            examples = [e for e in examples if e["family"] in set(fams)]
        ids = {e["id"] for e in examples}
        pairs = [p for p in read(args.data / f"pairs-{split}.jsonl") if p["a"] in ids and p["b"] in ids]
        folder = args.output / split
        folder.mkdir(parents=True, exist_ok=True)
        store, replies = folder / "replies.jsonl", {}
        keys = {e["id"]: hashlib.sha256((tag + e["prompt"]).encode()).hexdigest()[:16] for e in examples}
        if store.exists():
            for r in read(store):
                if keys.get(r["id"]) == r["key"]:
                    replies[r["id"]] = r["reply"]
        todo = [e for e in examples if e["id"] not in replies]
        if todo:
            if generate is None:
                from sook.llm import Generator
                generate = Generator(args.model, args.revision, args.backend, args.max_model_len, adapter=args.adapter)
            with progress(len(todo), split, "case") as bar:
                texts = generate([e["prompt"] for e in todo], args.max_new_tokens, bar=bar)
            with store.open("a", encoding="utf-8") as out:
                for e, t in zip(todo, texts, strict=True):
                    replies[e["id"]] = t
                    out.write(json.dumps({"id": e["id"], "key": keys[e["id"]], "reply": t}, ensure_ascii=False) + "\n")
        preds = {i: last_json(t) for i, t in replies.items() if i in ids}
        res = score_split(examples, pairs, preds)
        with (folder / "predictions.jsonl").open("w", encoding="utf-8") as out:
            for e in examples:
                out.write(json.dumps({"case_id": e["case_id"], "id": e["id"], "prediction": answer(preds.get(e["id"])),
                                      "impact": (preds.get(e["id"]) or {}).get("impact")}, ensure_ascii=False) + "\n")
        if split.startswith("f-"):
            cases = read(args.factorial / f"{split[2:]}.jsonl")
            keep = {e["case_id"] for e in examples}
            cases = [c for c in cases if c["case_id"] in keep]
            by_case = {e["case_id"]: answer(preds.get(e["id"])) for e in examples}
            res["factorial"] = F.summarize(F.rows(cases, by_case))
        (folder / "metrics.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        summary["splits"][split] = res
        fac = res.get("factorial", {})
        print(f"{split}: joint {res['joint']:.3f}, TCC {res['tcc'] if res['tcc'] is None else round(res['tcc'], 3)}, "
              f"PIR {res['pir']}, NSR {res['nsr']}" + (f", I {fac['interaction']['rate']:+.3f}" if fac else ""), flush=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def report(runs):
    cols = ("v2 IID joint", "v2 OOD joint", "f IID joint", "f OOD joint", "TCC", "PIR", "NSR", "revise", "preserve",
            "I (f IID)", "leak effect (f IID)", "leaked (f)")
    lines = ["| run | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    pct = lambda v, signed=False: "-" if v is None else (f"{100 * v:+.1f}" if signed else f"{100 * v:.1f}")  # noqa: E731
    for run_dir in runs:
        path = run_dir / "summary.json"
        if not path.exists():
            continue
        s = json.loads(path.read_text())["splits"]
        v2_ood = [s[k]["joint"] for k in s if k.startswith("v2-test_ood")]
        f_ood = [s[k]["joint"] for k in s if k.startswith("f-test_ood")]
        everything = list(s.values())
        fac = s.get("f-test", {}).get("factorial", {})
        leaked = _mean([v.get("factorial", {}).get("leaked", {}).get("rate") for v in everything])
        row = [pct(s.get("v2-test_iid", {}).get("joint")), pct(_mean(v2_ood)), pct(s.get("f-test", {}).get("joint")),
               pct(_mean(f_ood)), pct(_mean([v["tcc"] for v in everything])), pct(_mean([v["pir"] for v in everything])),
               pct(_mean([v["nsr"] for v in everything])), pct(_mean([v["revise"] for v in everything])),
               pct(_mean([v["preserve"] for v in everything])),
               pct(fac.get("interaction", {}).get("rate"), True), pct(fac.get("leak_effect", {}).get("rate"), True),
               pct(leaked)]
        lines.append(f"| {run_dir.name} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--revision")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/processed/lm"))
    p.add_argument("--factorial", type=Path, default=Path("data/processed/jtd-factorial"))
    p.add_argument("--splits", nargs="+", default=list(SPLITS))
    p.add_argument("--backend", choices=("auto", "vllm", "hf"), default="auto")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--limit", type=int, help="first N families per split")
    p.add_argument("--output", type=Path)
    p.add_argument("--report", type=Path, nargs="+")
    p.add_argument("--rescore", type=Path, nargs="+", help="eval folders to re-score from their cached replies")
    args = p.parse_args(argv)
    if not args.report and not args.rescore and not args.output:
        p.error("--output is required unless --report or --rescore is given")
    return args


def rescore(args):
    """Recompute every metric of finished eval folders from their replies; never generates."""
    def cached_only(prompts, *_, **__):
        raise RuntimeError(f"{len(prompts)} replies are not cached; run the eval stage instead")

    for folder in args.rescore:
        done = json.loads((folder / "summary.json").read_text())
        args.model, args.output = done["model"], folder
        args.adapter = Path(done["adapter"]) if done["adapter"] else None
        run(args, generate=cached_only)


if __name__ == "__main__":
    a = parse()
    if a.report:
        print(report(a.report))
    elif a.rescore:
        rescore(a)
    else:
        run(a)

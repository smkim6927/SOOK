"""Evaluate date interpretation using only dated public notices and the question."""
import argparse
from collections import Counter
from dataclasses import asdict
from functools import partial
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import mean, quantiles

from baselines.notice_text import latest_mention, resolve_text
from benchmarks.timelinegen.notices import CONDITIONS, make_family
from evaluation.metrics import rate
from sook.paired_sft import LetterSelector, MODEL, REVISION
from sook.tracking import advance, log_scores, progress, reporting_interval, tracking


def family_scores(rows):
    """Finish both worlds before counting a success on a matched pair."""
    scores = {"evidence_accuracy": rate(r["correct"] for r in rows)}
    for probe, metric in (("before", "before_accuracy"), ("after", "after_accuracy"),
                          ("unknown", "abstention_accuracy")):
        scores[metric] = rate(r["correct"] for r in rows if r["probe"] == probe)
    cells = {(r["condition"], r["world"], r["probe"]): r["correct"] for r in rows}
    if len(cells) != len(rows) or len(rows) != len(CONDITIONS) * 6:
        raise ValueError("a family needs both complete worlds for each condition")
    as_known, post_pairs = [], []
    for condition in CONDITIONS:
        joint = all(cells[condition, world, "after"] for world in (0, 1))
        scores[f"{condition}_post_pair"] = rate([joint])
        post_pairs.append(joint)
        for world in (0, 1):
            as_known.append(cells[condition, world, "before"] and cells[condition, world, "after"])
    scores["as_known_pair"] = rate(as_known)
    scores["post_pair"] = rate(post_pairs)
    return scores


def paired_interval(scores, reference, seed, draws=4000):
    if not scores or scores.keys() != reference.keys():
        raise ValueError("paired comparison needs the same nonempty set of families")
    differences = [scores[k] - reference[k] for k in sorted(scores)]
    rng = Random(seed)
    sampled = [mean(rng.choices(differences, k=len(differences))) for _ in range(draws)]
    limits = quantiles(sampled, n=40, method="inclusive")
    return {"delta": mean(differences), "ci95": [limits[0], limits[-1]], "families": len(differences),
            "draws": draws, "seed": seed}


def evaluate(name, families, writer, run, *, rule=None, model=None, batch_size=4):
    interval = reporting_interval(default=1)
    hits, counts = Counter(), Counter()
    family_pairs = {}
    tokens = queries = 0
    if run is not None:
        run.define_metric(f"{name}/*", step_metric=f"{name}/families")
    with progress(sum(map(len, families)), name, "query") as bar:
        for number, cases in enumerate(families, 1):
            rows = []
            for offset in range(0, len(cases), batch_size):
                batch = cases[offset:offset + batch_size]
                if model is None:
                    selected = [rule(case.snapshot) for case in batch]
                else:
                    selected = model.choose_batch([case.snapshot.prompt() for case in batch])
                    tokens += model.input_tokens
                for case, prediction in zip(batch, selected, strict=True):
                    if prediction is not None and all(n.id != prediction for n in case.snapshot.notices):
                        raise ValueError("selected an unavailable notice")
                    row = {"method": name, "family": case.family, "condition": case.condition,
                           "world": case.world, "probe": case.probe, "gold": case.gold,
                           "selected": prediction, "correct": prediction == case.gold}
                    writer.write(json.dumps(row) + "\n")
                    rows.append(row)
                queries += len(batch)
                advance(bar, len(batch))
            writer.flush()
            result = family_scores(rows)
            family_pairs[cases[0].family] = result["post_pair"]["rate"]
            for metric, value in result.items():
                hits[metric] += value["hits"]
                counts[metric] += value["n"]
            scores = {key: {"hits": hits[key], "n": n, "rate": hits[key] / n} for key, n in counts.items()}
            if run is not None and (number == 1 or number % interval == 0 or number == len(families)):
                log_scores(run, name, scores, families=number, queries=queries, input_tokens=tokens)
    return {"metrics": scores, "post_pair_by_family": family_pairs, "input_tokens": tokens}


def run_experiment(args):
    families = [list(make_family(i, args.seed)) for i in range(args.families)]
    args.output.mkdir(parents=True, exist_ok=True)
    config = {"families": args.families, "seed": args.seed, "conditions": CONDITIONS,
              "queries": sum(map(len, families)), "batch_size": args.batch_size,
              "model": args.model if args.qwen else None, "revision": args.revision,
              "adapter": str(args.adapter) if args.adapter else None}
    if args.adapter:
        with (args.adapter / "adapter_model.safetensors").open("rb") as weights:
            config["adapter_sha256"] = hashlib.file_digest(weights, "sha256").hexdigest()
    if args.qwen:
        import torch
        config["device"] = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if config["device"].startswith("cuda") and not torch.cuda.is_bf16_supported() else torch.bfloat16
        config["dtype"] = str(dtype)
        if args.model == MODEL and args.revision is None:
            config["revision"] = REVISION
    # A partial run retains its own predictions. A new invocation uses a fresh output directory.
    with (args.output / "config.json").open("x", encoding="utf-8") as out:
        out.write(json.dumps(config, indent=2) + "\n")
    with (args.output / "cases.jsonl").open("w", encoding="utf-8") as out:
        for cases in families:
            for case in cases:
                out.write(json.dumps(asdict(case), default=str) + "\n")
    methods = {}
    with tracking("public-notice-text", args.output, config) as run, \
            (args.output / "predictions.jsonl").open("w", encoding="utf-8") as out:
        for name, rule in (("latest_mention", latest_mention), ("literal_signed", partial(resolve_text, compose=False)),
                           ("composed_rule", partial(resolve_text, compose=True))):
            methods[name] = evaluate(name, families, out, run, rule=rule)
        if args.qwen:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.model, revision=config["revision"])
            base = AutoModelForCausalLM.from_pretrained(args.model, revision=config["revision"],
                                                        dtype=dtype, device_map={"": config["device"]})
            selector = LetterSelector(base.eval(), tokenizer)
            methods["qwen_base"] = evaluate("qwen_base", families, out, run,
                                             model=selector, batch_size=args.batch_size)
            if args.adapter:
                from peft import PeftModel
                selector.model = PeftModel.from_pretrained(base, args.adapter).eval()
                methods["adapter"] = evaluate("adapter", families, out, run,
                                              model=selector, batch_size=args.batch_size)
        reference = methods["literal_signed"]["post_pair_by_family"]
        comparisons = {name: paired_interval(result["post_pair_by_family"], reference, args.seed)
                       for name, result in methods.items() if name != "literal_signed"}
        if run is not None:
            for name, estimate in comparisons.items():
                run.summary[f"{name}/delta_vs_literal"] = estimate["delta"]
                run.summary[f"{name}/ci95_low"], run.summary[f"{name}/ci95_high"] = estimate["ci95"]
        report = {"config": config, "methods": methods, "post_pair_vs_literal": comparisons}
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, result in methods.items():
        joint = result["metrics"]["post_pair"]
        print(f"{name:16} {joint['hits']}/{joint['n']} matched-world post pairs")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--families", type=int, default=12)
    parser.add_argument("--seed", type=int, default=911)
    parser.add_argument("--qwen", action="store_true", help="also score the base checkpoint")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--device")
    parser.add_argument("--adapter", type=Path, help="also score this LoRA adapter with --qwen")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.families < 1 or args.batch_size < 1 or (args.adapter and not args.qwen):
        parser.error("families and batch size must be positive, and --adapter requires --qwen")
    run_experiment(args)


if __name__ == "__main__":
    main()

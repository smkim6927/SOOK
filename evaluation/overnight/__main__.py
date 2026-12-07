"""Run individual overnight stages or the independent P0/P1 queue."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import traceback

from sook.tracking import tracking
from . import ablation, common as io, scoring, stats


def record(root, name, state, detail):
    io.save(root / "status" / (name + ".json"), {"stage": name, "state": state, "detail": detail})


def report(root):
    rows = [io.read(p) for p in sorted((root / "status").glob("*.json"))]
    lines = ["# SOOK overnight experiments", "", "| Stage | Status | Detail |", "|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['stage']} | {r['state']} | {r['detail']} |")
    summary = root / "p0/summary.json"
    if summary.is_file():
        data = io.read(summary)
        lines += [
            "",
            "Corrected question accuracy. Method contrasts use paired case means and 25-test Holm correction.",
            "",
            "| Dataset | Corrected bitemporal | Full | BM25 | Bitemporal − BM25 | Holm p |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for d in io.COUNTS:
            c = next(x for x in data["comparisons"] if x["dataset"] == d and x["versus"] == "rag")
            rates = [data["metrics"][d + "/" + m]["all"]["rate"] for m in ("mem_bitemporal", "full", "rag")]
            lines.append(
                f"| {d} | {rates[0]:.3f} | {rates[1]:.3f} | {rates[2]:.3f} | {c['delta']:+.3f} | {c['holm_p']:.4g} |"
            )
        lines += [
            "",
            "Archived evidence IDs and generating prompts were not exported. Evidence accuracy is unavailable.",
        ]
    for d in ("atoke", "memconflict"):
        path = root / "p1" / d / "scores/summary.json"
        if path.exists():
            lines += [
                "",
                f"## P1 {d}",
                "",
                "| Arm | Accuracy | Budget-limited questions | Dropped facts |",
                "|---|---:|---:|---:|",
            ]
            for arm, value in io.read(path).items():
                lines.append(
                    f"| {arm} | {value['all']['rate']:.3f} | {value['budget_truncated_questions']} | {value['facts_dropped']} |"
                )
    io.atomic(root / "report.md", "\n".join(lines) + "\n")


def track(args, stage, config, values):
    os.environ.setdefault("WANDB_PROJECT", "SOOK")
    os.environ.setdefault("WANDB_CONSOLE", "off")
    run_id = "night-" + io.digest([args.output.resolve().name, stage, config])[:20]
    with tracking(
        f"overnight/{args.output.name}/{stage}",
        args.output,
        config,
        group="overnight-" + args.output.name,
        job_type=stage.split("-")[0],
        id=run_id,
        resume="allow",
    ) as run:
        if run is not None:
            run.summary.update(values)


def execute(args):
    stage = args.stage if not args.dataset else f"{args.stage}-{args.dataset}"
    if args.stage == "rescore":
        conf = scoring.rescore(args)
        values = {}
        for m in io.METHODS:
            rows = io.lines(args.output / "p0" / args.dataset / (m + ".jsonl"))
            values[m + "/accuracy"] = sum(r["answer_correct"] for r in rows) / len(rows)
        detail = f"{io.COUNTS[args.dataset] * len(io.METHODS):,} archived predictions rescored"
    elif args.stage == "summarize":
        result = stats.summarize(args)
        source = [io.read(args.output / "p0" / d / "manifest.json") for d in io.COUNTS]
        conf = {
            "input_configurations": [s["configuration_hash"] for s in source],
            "seed": io.SEED,
            "repository_sha": source[0]["repository_sha"],
            "judge_revision": scoring.JUDGE_REV,
        }
        values = {r["dataset"] + "/" + r["versus"] + "/holm_p": r["holm_p"] for r in result["comparisons"]}
        detail = "25 paired comparisons and clustered intervals"
    elif args.stage == "ablate":
        conf = ablation.run(args)
        values = {"questions": io.COUNTS[args.dataset], "arms": len(conf["arms"])}
        detail = f"{values['arms']} arms over {values['questions']} matched questions"
    elif args.stage == "score-ablation":
        summary = ablation.evaluate(args)
        conf = io.read(args.output / "p1" / args.dataset / "scores/manifest.json")
        values = {arm + "/accuracy": r["all"]["rate"] for arm, r in summary.items()}
        detail = f"{len(summary)} arms evaluated"
    record(args.output, stage, "completed", detail)
    track(args, stage, conf, values)


def queue(args):
    stages = [("rescore", d) for d in io.COUNTS] + [("summarize", None)]
    stages += [(step, d) for d in ("atoke", "memconflict") for step in ("ablate", "score-ablation")]
    if args.only != "all":
        stages = [s for s in stages if (s[0] in ("rescore", "summarize")) == (args.only == "p0")]
    failures = 0
    for step, d in stages:
        cmd = [
            sys.executable,
            "-m",
            "evaluation.overnight",
            step,
            "--archive",
            str(args.archive),
            "--output",
            str(args.output),
            "--backend",
            args.backend,
            "--device",
            args.device,
            "--batch-size",
            str(args.batch_size),
        ]
        if d:
            cmd += ["--dataset", d]
        if args.comparisons:
            cmd += ["--comparisons", str(args.comparisons)]
        if args.extra_arms:
            cmd.append("--extra-arms")
        if step == "score-ablation" and not (args.output / "status" / f"ablate-{d}.json").exists():
            record(args.output, f"{step}-{d}", "pending", "Requires generated predictions")
            continue
        if (
            step == "score-ablation"
            and io.read(args.output / "status" / f"ablate-{d}.json")["state"] != "completed"
        ):
            record(args.output, f"{step}-{d}", "pending", "Requires completed predictions")
            continue
        failures += subprocess.run(cmd).returncode != 0
    return bool(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("rescore", "summarize", "ablate", "score-ablation", "run", "report"))
    parser.add_argument(
        "--archive", type=Path, required=True, help="Directory containing the five archived dataset directories"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=io.COUNTS)
    parser.add_argument("--comparisons", type=Path, help="Original W&B comparisons CSV")
    parser.add_argument("--backend", choices=("vllm", "hf"), default="vllm")
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cpu", help="Independent equivalence judge device"
    )
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument(
        "--only", choices=("all", "p0", "p1"), default="all", help="Stages to schedule in run mode"
    )
    parser.add_argument("--extra-arms", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if (args.stage in ("rescore", "ablate", "score-ablation")) != bool(args.dataset):
        parser.error("--dataset is required only for individual dataset stages")
    if args.stage in ("ablate", "score-ablation") and args.dataset not in ("atoke", "memconflict"):
        parser.error("P1 supports atoke and memconflict")
    io.separate(args.archive, args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    # These two prerequisites are absent in this branch's pinned data/converters.
    record(
        args.output,
        "P2",
        "pending",
        "MemConflict needs adjudicated question-to-source spans and executable rule annotations",
    )
    record(
        args.output,
        "P3",
        "pending",
        "TEMPO and SOOK-JTD converters, qrels and version-pair validation are pending",
    )
    if args.stage == "report":
        report(args.output)
        return
    if args.stage == "run":
        result = queue(args)
        report(args.output)
        sys.exit(int(result))
    stage = args.stage if not args.dataset else f"{args.stage}-{args.dataset}"
    try:
        execute(args)
    except Exception:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        log = args.output / "failures" / f"{stage}-{stamp}.log"
        io.atomic(log, traceback.format_exc())
        record(args.output, stage, "failed", str(log.relative_to(args.output)))
        raise
    finally:
        report(args.output)


if __name__ == "__main__":
    main()

"""Run and score the external diagnostics (benchmarks/diagnostics.py) with an open LLM, optionally a LoRA adapter.

  python scripts/fetch_external.py --datasets exante beliefr alter
  python -m evaluation.diagnose --benches exante beliefr alter --model Qwen/Qwen3-8B --output RUN \
      [--conditions beliefr:direct alter:hints alter:explicit alter:shuffled] [--adapter DIR] [--limit N]
  python -m evaluation.diagnose --report RUN [RUN ...]       # markdown table of finished runs

Writes RUN/<bench>/<condition>/replies.jsonl (greedy replies, reused on a rerun with the same model,
revision, adapter, prompt and token budget), predictions.jsonl, metrics.json, and RUN/report.md.
Intervals are 95% percentile bootstraps over families (evaluation.joint_metrics.cluster_bootstrap).
Benchmark text stays under RUN: share predictions privately, commit only report.md.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from benchmarks import diagnostics as D
from evaluation.joint_metrics import cluster_bootstrap
from sook.tracking import progress, tracking


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _rate(rows, field="correct"):
    rows = [r for r in rows if r.get(field) is not None]
    return sum(bool(r[field]) for r in rows) / len(rows) if rows else None


def _ci(rows, statistic):
    if len({r["family"] for r in rows}) < 2:
        return None
    return cluster_bootstrap(rows, statistic, unit="family", draws=1000)


def _cell(rows, field="correct"):
    value = _rate(rows, field)
    return {"rate": value, "n": len(rows), "ci": _ci(rows, lambda s: _rate(s, field)) if value is not None else None}


def summarize(bench, rows):
    """Metrics of one benchmark condition from scored rows ({family, meta, gold, score fields})."""
    if bench == "exante":
        before = [r for r in rows if not r["after"]]
        after = [r for r in rows if r["after"]]
        both = {f for f in {r["family"] for r in before} & {r["family"] for r in after}}

        def balanced(sample):
            fams = defaultdict(lambda: [[], []])
            for r in sample:
                if r["family"] in both:
                    fams[r["family"]][r["after"]].append(r["correct"])
            vals = [(sum(b) / len(b) + sum(a) / len(a)) / 2 for b, a in fams.values() if b and a]
            return sum(vals) / len(vals) if vals else None

        paired = [r for r in rows if r["family"] in both]
        by_days = {str(d): _cell([r for r in rows if r["meta"]["days_before"] == d])
                   for d in sorted({r["meta"]["days_before"] for r in rows})}
        return {"before_abstain": _cell(before), "leak": _cell(before, "leak"), "guess": _cell(before, "guess"),
                "after_correct": _cell(after), "over_abstain": _cell(after, "over_abstain"),
                "balanced_paired": {"rate": balanced(paired), "n_families": len(both),
                                    "ci": _ci(paired, balanced) if both else None},
                "by_days_before": by_days}
    if bench == "beliefr":
        t = {r["family"]: r for r in rows if r["task"] == "t"}
        t1 = [r for r in rows if r["task"] == "t1"]
        kept = [r for r in t1 if t.get(r["family"], {}).get("correct")]
        pick = lambda xs, kind: [r for r in xs if r["meta"]["kind"] == kind]  # noqa: E731

        def breu(sample):
            u, m = _rate(pick(sample, "update")), _rate(pick(sample, "maintain"))
            return None if u is None or m is None else (u + m) / 2

        return {"step_t": _cell(list(t.values())),
                "update": _cell(pick(kept, "update")), "maintain": _cell(pick(kept, "maintain")),
                "breu": {"rate": breu(kept), "n": len(kept), "ci": _ci(kept, breu)},
                "update_all": _cell(pick(t1, "update")), "maintain_all": _cell(pick(t1, "maintain")),
                "breu_all": {"rate": breu(t1), "n": len(t1), "ci": _ci(t1, breu)}}
    out = {}
    for task in sorted({r["task"] for r in rows}):
        mine = [r for r in rows if r["task"] == task]
        out[task] = {"all": _cell(mine), "by_depth": {str(d): _cell([r for r in mine if r["meta"]["depth"] == d])
                                                       for d in sorted({r["meta"]["depth"] for r in mine})}}
    return out


def run(args, generate=None):
    wanted = {}
    for spec in args.conditions or []:
        bench, _, cond = spec.partition(":")
        wanted.setdefault(bench, []).append(cond)
    config = {"model": args.model, "revision": args.revision, "adapter": str(args.adapter) if args.adapter else None,
              "limit": args.limit, "scorer": "diagnostics-v1"}
    if args.api_extra:
        config["api_extra"] = json.loads(args.api_extra)
    args.output.mkdir(parents=True, exist_ok=True)
    for bench in args.benches:
        default = D.CONDITIONS[bench] if bench == "alter" else D.CONDITIONS[bench][:1]
        for cond in wanted.get(bench) or default:
            items = D.items(bench, cond, args.raw)
            if args.limit:
                fams = sorted({i["family"] for i in items})[:args.limit]
                items = [i for i in items if i["family"] in set(fams)]
            folder = args.output / bench / cond
            folder.mkdir(parents=True, exist_ok=True)
            tokens = D.TOKENS[cond]
            ident = [config["model"], config["revision"], config["adapter"]] + ([config["api_extra"]] if config.get("api_extra") else [])
            keys = {i["id"]: _sha(json.dumps(ident + [i["prompt"], tokens])) for i in items}
            store, found = folder / "replies.jsonl", {}
            if store.exists():
                for line in store.read_text(encoding="utf-8").splitlines():
                    r = json.loads(line)
                    if keys.get(r["id"]) == r["key"]:
                        found[r["id"]] = r["reply"]
            todo = [i for i in items if i["id"] not in found]
            if todo:
                if generate is None:
                    from sook.llm import Generator
                    generate = Generator(args.model, args.revision, args.backend, args.max_model_len, adapter=args.adapter,
                                         api_extra=config.get("api_extra"))
                with progress(len(todo), f"{bench}/{cond}", "item") as bar, store.open("a", encoding="utf-8") as out:
                    for start in range(0, len(todo), 256):  # saved chunk by chunk: a failure loses one chunk at most
                        part = todo[start:start + 256]
                        texts = generate([i["prompt"] for i in part], tokens, bar=bar)
                        for i, text in zip(part, texts, strict=True):
                            found[i["id"]] = text
                            out.write(json.dumps({"id": i["id"], "key": keys[i["id"]], "reply": text}, ensure_ascii=False) + "\n")
                        out.flush()
            rows = []
            with (folder / "predictions.jsonl").open("w", encoding="utf-8") as out:
                for i in items:
                    row = {"id": i["id"], "family": i["family"], "task": i["task"], "meta": i["meta"], "gold": i["gold"],
                           **D.score(i, found[i["id"]])}
                    rows.append(row)
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
            result = {"bench": bench, "condition": cond, "config": config, "n": len(rows), **summarize(bench, rows)}
            (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(f"{bench}/{cond}: {headline(result)}", flush=True)
            with tracking(f"diag/{bench}/{cond}", folder, {**config, "bench": bench, "condition": cond},
                          group=f"diag-{args.model.split('/')[-1]}", job_type=bench) as wb:
                if wb is not None:
                    wb.summary.update(flat(result))
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (args.output / "report.md").write_text(report([args.output]), encoding="utf-8")


def flat(result, prefix=""):
    out = {}
    for k, v in result.items():
        if isinstance(v, dict) and "rate" in v:
            if v["rate"] is not None:
                out[prefix + k] = v["rate"]
        elif isinstance(v, dict) and k != "config":
            out.update(flat(v, prefix + k + "/"))
    return out


def _pct(cell):
    if not cell or cell.get("rate") is None:
        return "-"
    ci = cell.get("ci")
    return f"{100 * cell['rate']:.1f}" + (f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]" if ci else "")


def headline(r):
    if r["bench"] == "exante":
        return (f"leak {_pct(r['leak'])}, before abstain {_pct(r['before_abstain'])}, after correct "
                f"{_pct(r['after_correct'])}, balanced {_pct(r['balanced_paired'])}")
    if r["bench"] == "beliefr":
        return f"update {_pct(r['update'])}, maintain {_pct(r['maintain'])}, BREU {_pct(r['breu'])}"
    return ", ".join(f"{t} {_pct(r[t]['all'])}" for t in ("GOD", "CSD") if t in r)


def report(runs):
    lines = ["# External diagnostics", "",
             "95% family-bootstrap intervals in brackets. ExAnte: abstain before the event, give the date after it. "
             "Belief-R: update and maintain accuracy on pairs whose step-t question was right. "
             "ALTER: accuracy; depth = released path length.", ""]
    for run_dir in runs:
        cfg = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
        lines += [f"## {run_dir.name}", "", f"model `{cfg.get('model')}`, adapter `{cfg.get('adapter')}`", ""]
        for path in sorted(run_dir.glob("*/*/metrics.json")):
            r = json.loads(path.read_text())
            lines.append(f"- **{r['bench']} / {r['condition']}** (n={r['n']}): {headline(r)}")
            if r["bench"] == "alter":
                for t in ("GOD", "CSD"):
                    if t in r:
                        depth = ", ".join(f"{d}: {_pct(c)}" for d, c in r[t]["by_depth"].items())
                        lines.append(f"  - {t} by depth: {depth}")
        lines.append("")
    return "\n".join(lines)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--benches", nargs="+", choices=D.BENCHES, default=list(D.BENCHES))
    p.add_argument("--conditions", nargs="*", help="bench:condition (default: every ALTER condition, Belief-R direct)")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--revision")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--backend", choices=("auto", "vllm", "hf", "openrouter"), default="auto")
    p.add_argument("--api-extra", help="openrouter: JSON merged into each request")
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--limit", type=int, help="first N families per benchmark condition")
    p.add_argument("--raw", type=Path, default=D.RAW)
    p.add_argument("--output", type=Path)
    p.add_argument("--report", type=Path, nargs="+", help="only write the markdown report of these runs")
    args = p.parse_args(argv)
    if not args.report and not args.output:
        p.error("--output is required unless --report is given")
    return args


if __name__ == "__main__":
    a = parse()
    if a.report:
        print(report(a.report))
    else:
        run(a)

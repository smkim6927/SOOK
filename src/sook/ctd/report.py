"""Markdown tables over CTD runs (aggregates only).

  python -m sook.ctd.report RUNS_FOLDER > table.md
  python -m sook.ctd.report RUNS_FOLDER --aggregate > table.md   # mean +- sd over seeds

One row per run folder with eval/*/metrics.json: encoder, representation, interaction, training
budget (cases per split x epochs; "all" = every case), parameters (interaction head / total; the
interaction modules are not matched across kinds, so read scores with them), then per split the
hybrid joint exact match and the neural
joint version accuracy, and a second table with calibration (temperature ECE, AURC) and the
dependence check (observed JVA minus the independent and component references).
"""
import argparse
import json
from pathlib import Path
import statistics

SPLITS = ("dev", "test_iid", "test_ood_ops", "test_ood_depth", "test_ood_roles", "test_ood_time", "test_ood_arity")


def _metric(run, split, read):
    path = run / "eval" / split / "metrics.json"
    return read(json.loads(path.read_text())) if path.exists() else None


def _spread(values):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.fmean(values):.3f} ± {sd:.3f}"


def aggregate(runs):
    """One row per configuration apart from the seed: mean +- sd (sample) over its seeds."""
    groups = {}
    for run in runs:
        config = json.loads((run / "config.json").read_text())
        key = json.dumps({k: v for k, v in config.items() if k != "seed"}, sort_keys=True)
        groups.setdefault(key, []).append((config, run))
    print("Hybrid joint exact match, mean ± sd over seeds (sample sd; one seed: sd 0).\n")
    print("| interaction | repr. | budget (params) | set pref. | pretrain | epochs | seeds | params (head) | "
          + " | ".join(SPLITS) + " |")
    print("|" + "---|" * (8 + len(SPLITS)))
    for members in sorted(groups.values(), key=lambda m: (m[0][0].get("interaction_budget", 0), m[0][0]["interaction"])):
        config = members[0][0]
        heads = sorted({json.loads((r / "provenance.json").read_text()).get("parameters", {}).get("interaction")
                        for _, r in members}, key=str)
        cells = [_spread(_metric(r, split, lambda m: m["hybrid"]["joint"]["rate"]) for _, r in members)
                 for split in SPLITS]
        print(f"| {config['interaction']} | {config['representation']} | {config.get('interaction_budget') or '-'} | "
              f"{config['set_preference']} | {config['pretrain_epochs']} | {config['epochs']} | "
              f"{', '.join(str(c['seed']) for c, _ in members)} | {'/'.join(map(str, heads))} | " + " | ".join(cells) + " |")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("--aggregate", action="store_true", help="mean +- sd over seeds per configuration")
    args = parser.parse_args(argv)
    runs = sorted(p for p in args.runs.iterdir() if (p / "eval").is_dir())
    if args.aggregate:
        print(f"# CTD runs in {args.runs}, aggregated over seeds\n")
        return aggregate(runs)
    print(f"# CTD runs in {args.runs}\n")
    print("Joint exact match (hybrid: decisions executed from the predicted versions) / joint version accuracy "
          "(neural). Values are fractions.\n")
    print("| run | encoder | repr. | interaction | pretrain | set pref. | budget | params (head/total) | "
          + " | ".join(SPLITS) + " |")
    print("|" + "---|" * (8 + len(SPLITS)))
    extra = []
    for run in runs:
        config = json.loads((run / "config.json").read_text())
        prov = json.loads((run / "provenance.json").read_text())
        cells = []
        for split in SPLITS:
            path = run / "eval" / split / "metrics.json"
            if not path.exists():
                cells.append("-")
                continue
            m = json.loads(path.read_text())
            cells.append(f"{m['hybrid']['joint']['rate']:.3f} / {m['neural']['jva']:.3f}")
            if split in ("test_iid", "test_ood_arity"):
                cal = m["calibration"].get("temperature", {})
                dep = m["dependence"]
                extra.append((run.name, split, cal.get("ece"), cal.get("aurc"), dep["excess_over_independent"],
                              dep["excess_over_component"], m["extended"]["complete_evidence_recall"],
                              m["neural"]["d1_label_accuracy"]))
        params = prov.get("parameters", {})
        budget = f"{config.get('limit') or 'all'} x {config['epochs']}"
        print(f"| {run.name} | {prov['encoder']} | {config['representation']} | {config['interaction']} | "
              f"{config['pretrain_epochs']} | {config['set_preference']} | {budget} | "
              f"{params.get('interaction')}/{params.get('total')} | " + " | ".join(cells) + " |")
    print("\n| run | split | ECE (temperature, 10 bins) | AURC | JVA - independent ref. | JVA - component ref. | "
          "complete evidence recall | D1 label acc. (neural) |")
    print("|---|---|---|---|---|---|---|---|")
    fmt = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    for name, split, *values in extra:
        print(f"| {name} | {split} | " + " | ".join(fmt(v) for v in values) + " |")


if __name__ == "__main__":
    main()

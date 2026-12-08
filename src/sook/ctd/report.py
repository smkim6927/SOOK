"""Markdown tables over CTD runs (aggregates only).

  python -m sook.ctd.report RUNS_FOLDER > table.md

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

SPLITS = ("dev", "test_iid", "test_ood_ops", "test_ood_depth", "test_ood_roles", "test_ood_time", "test_ood_arity")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path)
    args = parser.parse_args(argv)
    runs = sorted(p for p in args.runs.iterdir() if (p / "eval").is_dir())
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

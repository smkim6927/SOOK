"""Validate official records and prepare external evaluation inputs. No external data enters training."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import os
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.adapters import atoke, longmemeval, memconflict, memoryagentbench, minteval, timeconflict
from benchmarks.adapters.native import source_rows

NATIVE = {"memconflict": memconflict.questions, "minteval": minteval.questions,
          "longmemeval": longmemeval.questions, "atoke": atoke.questions,
          "memoryagentbench": memoryagentbench.questions}


def index_native(paths, dataset, dest):
    counts = {}
    with (dest / "questions.jsonl").open("w", encoding="utf-8") as out:
        for path in paths:
            num_rows = 0
            kinds = Counter()
            for i, row in enumerate(source_rows(path)):
                num_rows += 1
                for q in NATIVE[dataset](row):
                    if not isinstance(q.question, str) or not q.question.strip() or q.answer is None:
                        raise ValueError(f"missing native QA: {path.name}, row {i}, key {q.key}")
                    out.write(json.dumps({"file": path.name, "row": i, **asdict(q)},
                                         ensure_ascii=False) + "\n")
                    kinds[q.kind] += 1
            counts[path.name] = {"source_rows": num_rows, "questions": sum(kinds.values()),
                                 "question_types": dict(kinds)}
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--datasets", nargs="+", choices=["timeconflict", *NATIVE],
                        default=["timeconflict", *NATIVE])
    args = parser.parse_args()
    lock = json.loads((ROOT / "configs/sources.lock.json").read_text())["datasets"]
    for name in args.datasets:
        dest = args.output / name
        dest.mkdir(parents=True, exist_ok=True)
        paths = [args.raw / name / f["name"] for f in lock[name]["files"]]
        for path in paths:
            if not path.is_file():
                parser.error(f"{path} is missing. Run sh scripts/fetch_external.sh --datasets {name}")
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            stage = Path(tmp)
            if name == "timeconflict":
                stats = {p.name: timeconflict.prepare(p, stage) for p in paths}
            else:
                stats = index_native(paths, name, stage)
            (stage / "inventory.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
            for path in sorted(stage.iterdir()):
                os.replace(path, dest / path.name)
        print(f"{name}: {sum(s['source_rows'] for s in stats.values()):,} raw rows, "
              f"{sum(s['questions'] for s in stats.values()):,} indexed queries", flush=True)


if __name__ == "__main__":
    main()

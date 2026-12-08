"""Build the Korean statute temporal benchmark from a legalize-kr clone.

Example:
  git clone --filter=blob:none --no-checkout https://github.com/legalize-kr/legalize-kr.git \
      external/repos/legalize-kr
  python scripts/build_kr_law.py --repo external/repos/legalize-kr
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import date
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.kr_law import corpus as kc  # noqa: E402
from benchmarks.kr_law import tasks as kt  # noqa: E402

SOURCE_URL = "https://github.com/legalize-kr/legalize-kr"
DEFAULT_FAMILIES = [
    "행정기본법", "행정절차법", "지방재정법", "지방자치단체보조금관리에관한법률",
    "지방자치단체를당사자로하는계약에관한법률", "국가재정법", "보조금관리에관한법률", "지방자치법",
    "지방세기본법", "공공기관의정보공개에관한법률", "국가를당사자로하는계약에관한법률", "지방공기업법",
    "지방회계법", "지방세징수법", "민원처리에관한법률", "행정규제기본법", "행정심판법", "행정조사기본법",
    "공유재산및물품관리법", "지방교부세법",
]
DEFAULT_SIZES = {"T1": 20000, "T2": 10000, "T3": 8000, "T4": 8000}
TASK_DIRS = {"T1": "t1_version_at_date", "T2": "t2_as_known", "T3": "t3_joint_version", "T4": "t4_anchor"}


def _json(value):
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(type(value))


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=_json) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(ROOT / "external/repos/legalize-kr"))
    ap.add_argument("--families", nargs="+", default=DEFAULT_FAMILIES, help="statute directories under kr/")
    ap.add_argument("--output", default=str(ROOT / "data/processed/kr_law"))
    ap.add_argument("--seed", type=int, default=911)
    ap.add_argument("--test-families", nargs="*", default=None)
    ap.add_argument("--dev-families", nargs="*", default=None)
    for task, size in DEFAULT_SIZES.items():
        ap.add_argument(f"--{task.lower()}-size", type=int, default=size, help=f"max {task} items (all splits)")
    ap.add_argument("--trust-omitted-proviso", action="store_true",
                    help="treat '<단서 생략>' as irrelevant when the main clause matches the frontmatter "
                         "(default: such versions are ambiguous)")
    args = ap.parse_args(argv)

    repo, out = Path(args.repo), Path(args.output)
    revision = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    print(f"legalize-kr @ {revision}", flush=True)
    histories = kc.file_histories(repo, [f"kr/{f}/" for f in args.families])
    missing = [f for f in args.families if not any(p.split("/")[1] == f for p in histories)]
    if missing:
        raise SystemExit(f"statutes not found in the clone: {missing}")
    corpus = kc.build_corpus(repo, args.families, args.trust_omitted_proviso, histories)
    lenient = None
    if not args.trust_omitted_proviso:
        alt = kc.build_corpus(repo, args.families, True, histories)
        lenient = {"ambiguous_article_versions": sum(v.ambiguous_effective for v in alt.article_versions)}
    stats = kc.corpus_stats(corpus)
    print(json.dumps(stats, ensure_ascii=False), flush=True)

    splits = kt.assign_splits(args.families, args.seed, test=args.test_families, dev=args.dev_families)
    ctx = kt.Context(corpus, args.seed)
    generators = {"T1": kt.generate_t1, "T2": kt.generate_t2, "T3": kt.generate_t3, "T4": kt.generate_t4}
    sizes = {t: getattr(args, f"{t.lower()}_size") for t in generators}
    rng = random.Random(f"sample-{args.seed}")
    task_items, candidate_counts = {}, {}
    for task, generate in generators.items():
        items = generate(ctx, splits)
        candidate_counts[task] = len(items)
        task_items[task] = kt.subsample(items, sizes[task], rng)

    written = []
    fv_rows = [{**asdict(v)} for v in corpus.file_versions]
    av_rows = []
    for v in corpus.article_versions:
        row = asdict(v)
        row.update(effective_from=v.effective_from, ambiguous_effective=v.ambiguous_effective)
        av_rows.append(row)
    for name, rows in (("corpus/file_versions.jsonl", fv_rows), ("corpus/article_versions.jsonl", av_rows)):
        write_jsonl(out / name, rows)
        written.append(out / name)
    counts = {}
    for task, items in task_items.items():
        parts = kt.by_split(items)
        counts[task] = {s: len(parts[s]) for s in kt.SPLITS}
        for split, rows in parts.items():
            path = out / "tasks" / TASK_DIRS[task] / f"{split}.jsonl"
            write_jsonl(path, rows)
            written.append(path)
    all_items = [i for items in task_items.values() for i in items]
    docs, queries, qrels = kt.beir_view(corpus, all_items, ctx)
    write_jsonl(out / "beir/corpus.jsonl", docs)
    write_jsonl(out / "beir/queries.jsonl", queries)
    written += [out / "beir/corpus.jsonl", out / "beir/queries.jsonl"]
    for split, rows in qrels.items():
        path = out / "beir/qrels" / f"{split}.tsv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("query-id\tcorpus-id\tscore\n" + "".join(f"{q}\t{c}\t{s}\n" for q, c, s in rows),
                        encoding="utf-8")
        written.append(path)

    manifest = {
        "source": {"url": SOURCE_URL, "revision": revision,
                   "license": "statute text: public work (저작권법 제7조); repository structure/metadata: MIT "
                              "(stated in README; no LICENSE file in the repository)"},
        "families": args.families,
        "files": sorted(f"{a}/{b}" for a, b in corpus.files()),
        "splits": {s: sorted(f for f, v in splits.items() if v == s) for s in kt.SPLITS},
        "seed": args.seed,
        "trust_omitted_proviso": args.trust_omitted_proviso,
        "corpus": stats,
        "lenient_policy_preview": lenient,
        "task_candidates_before_sampling": candidate_counts,
        "task_sizes": sizes,
        "counts": counts,
        "beir": {"documents": len(docs), "queries": len(queries),
                 "qrels": {s: len(r) for s, r in qrels.items()}},
        "excluded_items": dict(sorted(ctx.excluded.items())),
        "files_sha256": {str(p.relative_to(out)): sha256(p) for p in written},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=_json) + "\n",
                                       encoding="utf-8")
    print(json.dumps({"counts": counts, "beir": manifest["beir"], "excluded": manifest["excluded_items"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

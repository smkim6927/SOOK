"""Convert TEMPO (tempo26/Tempo on Hugging Face) to the BEIR layout read by evaluation/retrieval_eval.py.

  python scripts/fetch_tempo.py [--revision SHA] [--output data/processed/tempo]

Per domain, writes <out>/<domain>/{corpus.jsonl, queries.jsonl, qrels/test.tsv} for whole queries
and <out>/<domain>-steps/ for TEMPO's step-wise retrieval (query + "\\n\\nStep: " + step, as in the
official run_step.py; the family is the parent query, so its steps are resampled together).
A query's negative_ids go to metadata.excluded and are never ranked, as in the official code.
Only qrels-based metrics (nDCG@10, Recall) are used: TEMPO's temporal coverage/precision need an
LLM judge. Run where Hugging Face is reachable (the A100 machine); needs `datasets`.
"""
import argparse
import hashlib
import json
from pathlib import Path

DOMAINS = ["bitcoin", "cardano", "economics", "genealogy", "history", "hsm", "iota", "law", "monero",
           "politics", "quant", "travel", "workplace"]
REPO = "tempo26/Tempo"


def write(folder, corpus, queries, qrels):
    (folder / "qrels").mkdir(parents=True, exist_ok=True)
    (folder / "corpus.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in corpus), encoding="utf-8")
    (folder / "queries.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in queries), encoding="utf-8")
    (folder / "qrels/test.tsv").write_text("query-id\tcorpus-id\tscore\n" + "".join(f"{q}\t{d}\t1\n" for q, d in qrels),
                                           encoding="utf-8")


def main():
    from datasets import load_dataset
    from huggingface_hub import HfApi
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--revision", help="dataset commit; default: the current main, recorded in the manifest")
    parser.add_argument("--output", type=Path, default=Path("data/processed/tempo"))
    parser.add_argument("--domains", nargs="+", default=DOMAINS, choices=DOMAINS)
    args = parser.parse_args()
    revision = args.revision or HfApi().dataset_info(REPO).sha
    manifest = {"source": REPO, "revision": revision, "domains": {}}
    for domain in args.domains:
        get = lambda config: load_dataset(REPO, config, split=domain, revision=revision)  # noqa: E731
        corpus = [{"_id": str(d["id"]), "text": d["content"]} for d in get("documents")]
        examples = list(get("examples"))
        queries = [{"_id": str(e["id"]), "text": e["query"],
                    "metadata": {"family": str(e["id"]), "excluded": [x for x in e.get("negative_ids") or [] if x != "N/A"]}}
                   for e in examples]
        write(args.output / domain, corpus, queries, [(str(e["id"]), str(g)) for e in examples for g in e["gold_ids"]])
        rows = list(get("steps"))
        flat = {"q_id", "step_id", "step", "gold_ids", "query"}  # the layout the official run_step.py reads
        if rows and flat <= rows[0].keys():
            steps = [s for s in rows if s["gold_ids"]]
            step_queries = [{"_id": str(s["step_id"]), "text": f"{s['query']}\n\nStep: {s['step']}",
                             "metadata": {"family": str(s["q_id"]),
                                          "excluded": [x for x in s.get("excluded_ids") or [] if x != "N/A"]}}
                            for s in steps]
            write(args.output / f"{domain}-steps", corpus, step_queries,
                  [(str(s["step_id"]), str(g)) for s in steps for g in s["gold_ids"]])
        else:  # the dataset card describes a different layout; do not guess its meaning
            steps = []
            print(f"{domain}: steps skipped, unexpected fields {sorted(rows[0]) if rows else []}", flush=True)
        manifest["domains"][domain] = {"documents": len(corpus), "queries": len(queries), "steps": len(steps)}
        print(domain, manifest["domains"][domain], flush=True)
    for path in sorted(args.output.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest.setdefault("sha256", {})[str(path.relative_to(args.output))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""FiscalQA Pro (fiscal-fr-bench, CC BY 4.0 data) as a version-retrieval task in the BEIR layout.

  python scripts/fetch_external.py --datasets fiscalqa    # pinned repo + SHA-256-checked files in data/raw/fiscalqa
  python -m benchmarks.adapters.fiscalqa --source data/raw/fiscalqa --output data/processed/fiscalqa

Documents are the 32,436 article versions of the French tax code (title: code article number;
metadata: article id `cid`, state, effective_from/until as ISO days, `2999-01-01` = open).
Queries are the 209 scored R3 temporal questions (`scored209_qids.txt`); the gold is the article
version in force on the question's `date_anchor`, so success@1 is version-ID accuracy and the
article (`cid`) of the top document separates article retrieval from version choice. The family is
the article (33 clusters). Questions carry the authors' canary record, which is skipped here: do
not put this benchmark into training data.
"""
import argparse
import hashlib
import json
from pathlib import Path

CODES = {"LEGITEXT000006069577": "CGI", "LEGITEXT000006069583": "LPF", "LEGITEXT000006069568": "CGI annexe I",
         "LEGITEXT000006069569": "CGI annexe II", "LEGITEXT000006069574": "CGI annexe III",
         "LEGITEXT000006069576": "CGI annexe IV"}


def day(value):
    return value.date().isoformat() if value is not None else None


def corpus(source):
    import pyarrow.parquet as pq
    table = pq.read_table(Path(source) / "articles_cgi_versioned.parquet",
                          columns=["id", "cid", "num", "etat", "texte_clean", "date_debut", "date_fin", "code_id"])
    for row in table.to_pylist():
        until = day(row["date_fin"])
        yield {"_id": row["id"], "title": f"{CODES.get(row['code_id'], row['code_id'])} article {row['num']}",
               "text": row["texte_clean"] or "",
               "metadata": {"cid": row["cid"], "state": row["etat"], "effective_from": day(row["date_debut"]),
                            "effective_until": None if until == "2999-01-01" else until}}


def queries(source):
    root = Path(source)
    scored = set((root / "scored209_qids.txt").read_text().split())
    for q in json.loads((root / "questions.json").read_text(encoding="utf-8")):
        if q.get("qid") in scored:
            yield {"_id": q["qid"], "text": q["prompt"],
                   "metadata": {"date": q["date_anchor"], "family": q["gold"]["article_cid"],
                                "cid": q["gold"]["article_cid"]}}, q["gold"]["version_id"]


def build(source, output):
    output = Path(output)
    (output / "qrels").mkdir(parents=True, exist_ok=True)
    docs = list(corpus(source))
    items = list(queries(source))
    known = {d["_id"] for d in docs}
    missing = [qid for (q, gold) in items for qid in [q["_id"]] if gold not in known]
    if missing:
        raise SystemExit(f"gold versions missing from the corpus for {missing[:5]}")
    (output / "corpus.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs), encoding="utf-8")
    (output / "queries.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q, _ in items),
                                          encoding="utf-8")
    (output / "qrels/test.tsv").write_text("query-id\tcorpus-id\tscore\n" + "".join(f"{q['_id']}\t{g}\t1\n" for q, g in items),
                                           encoding="utf-8")
    manifest = {"source": "https://github.com/rosecymbler/fiscal-fr-bench", "documents": len(docs), "queries": len(items),
                "families": len({q["metadata"]["family"] for q, _ in items}),
                "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.rglob("*"))
                           if p.is_file() and p.name != "manifest.json"}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=Path("data/raw/fiscalqa"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/fiscalqa"))
    args = parser.parse_args()
    print(json.dumps({k: v for k, v in build(args.source, args.output).items() if k != "sha256"}, indent=2))


if __name__ == "__main__":
    main()

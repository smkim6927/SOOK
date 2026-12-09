"""Clause transcription errors of an LLM transcription run, gold beside transcribed.

  python -m evaluation.jtd_errors RUN --data data/processed/jtd-v2 [--conditions extract guided] [--examples 3]

For each transcription condition of RUN (written by evaluation.jtd_llm) and each split in it: failures
by cause (no JSON, schema, execution) with the most common messages; lenity and version-clause
errors by the gold clause's form (lenity present or none; clause none, transitional/<operator>,
exemption) and kind (absent, missing, spurious, wrong:<fields>); joint exact match with every clause
right and with some clause wrong; and examples of each error, gold -> transcribed. Markdown on stdout.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from evaluation.jtd_llm import _kind, _types

CONDITIONS = ("extract", "guided", "guided_retry", "staged", "staged_retry")


def form(clause):
    if clause is None:
        return "none"
    return f"transitional/{clause.get('op', 'all')}" if clause["type"] == "transitional" else clause["type"]


def clause_errors(gold, data):
    """[(part, gold form, kind, record id, gold, transcribed)] of one case; kind "ok" when they agree."""
    rules = {r["id"]: r for r in data["rules"]}
    versions = {v["id"]: v for r in data["rules"] for v in r["versions"]}
    out = []
    for r in gold["rules"]:
        mine = rules.get(r["id"])
        got = mine.get("lenity") if mine else None
        kind = "ok" if mine is not None and got == r["lenity"] else _kind(got, r["lenity"], mine is not None)
        out.append(("lenity", "present" if r["lenity"] else "none", kind, r["id"], r["lenity"], got))
        for v in r["versions"]:
            mine = versions.get(v["id"])
            got = mine.get("clause") if mine else None
            kind = "ok" if mine is not None and got == v["clause"] else _kind(got, v["clause"], mine is not None)
            out.append(("clause", form(v["clause"]), kind, v["id"], v["clause"], got))
    return out


def _share(hits, n):
    return f"{hits}/{n} ({hits / n:.3f})" if n else "-"


def report(cond, split, rows, gold, examples):
    diag = [r.get("diagnostics") or {} for r in rows]
    print(f"## {cond} / {split}\n")
    print(f"cases {len(rows)}; joint {_share(sum(bool(r['joint']) for r in rows), len(rows))}; "
          f"no JSON {sum(not d.get('parsed') for d in diag)}; schema {sum('schema' in d for d in diag)}; "
          f"execution {sum('execute' in d for d in diag)}; retried {sum(bool(d.get('retried')) for d in diag)}\n")
    for name, key in (("schema", "schema"), ("execution", "execute")):
        top = list(_types(d[key] for d in diag if key in d).items())[:5]
        if top:
            print(f"most common {name} failures: " + "; ".join(f"{k} ({n})" for k, n in top) + "\n")
    table, samples, clean = Counter(), {}, {True: [0, 0], False: [0, 0]}
    for row, d in zip(rows, diag, strict=True):
        data = d.get("transcription")
        if data is None:
            continue
        errs = clause_errors(gold[row["case_id"]], data)
        for part, shape, kind, rid, want, got in errs:
            table[part, shape, kind] += 1
            if kind != "ok":
                samples.setdefault((part, shape, kind), []).append((row["case_id"], rid, want, got))
        right = all(e[2] == "ok" for e in errs)
        clean[right][0] += bool(row["joint"])
        clean[right][1] += 1
    print("| part | gold form | n | right | errors |\n|---|---|---|---|---|")
    for part, shape in sorted({(p, s) for p, s, _ in table}):
        kinds = {k: n for (p, s, k), n in table.items() if (p, s) == (part, shape)}
        n = sum(kinds.values())
        wrong = ", ".join(f"{k} {c}" for k, c in sorted(kinds.items(), key=lambda kv: -kv[1]) if k != "ok") or "-"
        print(f"| {part} | {shape} | {n} | {_share(kinds.get('ok', 0), n)} | {wrong} |")
    print(f"\njoint with every clause right: {_share(*clean[True])}; with some clause wrong: {_share(*clean[False])} "
          "(transcriptions that fit the schema)\n")
    for (part, shape, kind), found in sorted(samples.items(), key=lambda kv: -len(kv[1])):
        print(f"- {part} {shape}, {kind} ({len(found)}):")
        for cid, rid, want, got in found[:examples]:
            print(f"  - {cid} {rid}: {json.dumps(want, ensure_ascii=False)} -> {json.dumps(got, ensure_ascii=False)}")
    print()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/processed/jtd-v2"))
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--examples", type=int, default=3)
    args = parser.parse_args(argv)
    print(f"# Transcription errors in {args.run}\n")
    for cond in args.conditions:
        for path in sorted((args.run / cond).glob("*/predictions.jsonl")):
            split = path.parent.name
            with (args.data / f"{split}.jsonl").open(encoding="utf-8") as src:
                gold = {c["case_id"]: c["input"] for c in map(json.loads, filter(str.strip, src))}
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            report(cond, split, rows, gold, args.examples)


if __name__ == "__main__":
    main()

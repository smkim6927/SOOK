"""Where the errors of a SOOK-Real evaluation sit (CPU; reads the cached replies of eval folders).

  python scripts/real_breakdown.py experiments/runs/lm-Qwen3-8B/eval-real/base \\
      experiments/runs/lm-Qwen3-8B-real/eval-real/cad+-s777 [--split rs-test]

For each folder: the error of every cell by condition of the case, and for statutes the direction of the wrong
answers (an older or a newer version than the gold). Conditions: number of records shown in C11; days from the
cutoff to the late record; whether the late record took effect on its promulgation day; and, for appeals, the
outcome class and whether the Supreme Court ruling is after the model's own knowledge cutoff (--model-cutoff);
for the v1 tasks (rc-test, rf-test) the placement, the number of excluded versions, whether the amendment the
citation names is itself a record, the court, the decade and the facts tier.
"""
import argparse
from collections import defaultdict
from datetime import date
import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "."]
from evaluation.jtd_llm import last_json  # noqa: E402
from sook.lm import real as R  # noqa: E402

CELLS = R.CELLS


def predictions(folder, split):
    """{example id: answered value} from the cached replies; an audit's regenerated answers replace the first."""
    out = {}
    for name in ("replies.jsonl", "regenerated.jsonl"):
        path = folder / split / name
        if not path.exists():
            continue
        for row in R.read(path):
            obj = last_json(row["reply"] or "")
            value = obj.get("versions") if isinstance(obj, dict) and isinstance(obj.get("versions"), dict) else None
            value = value and {str(k): str(v) for k, v in value.items()}  # as the scorer reads them (a count may be a number)
            if name == "replies.jsonl" or value is not None:
                out[row["id"]] = value  # {output: value}; None when the reply does not parse
    return out


def bucket(value, edges):
    for e in edges:
        if value <= e:
            return f"<={e}"
    return f">{edges[-1]}"


def conditions(c11, model_cutoff):
    """{condition name: bucket} of a family, read from its C11 case."""
    late = [r for r in c11["records"] if r["id"] in R.late_records(c11)]
    out = {"records": bucket(len(c11["records"]), (2, 3, 5, 8))}
    if R.kind(c11) in ("role", "long"):  # probes of their own kind (docs/52)
        m = c11["meta"]
        out |= {"placement": m["placement"]}
        if R.kind(c11) == "role":
            out["cutoff names"] = c11["basis"]
            new = c11["records"][-1]
            gap = (date.fromisoformat(new["effective"]) - date.fromisoformat(new["promulgated"])).days
            out["days promulgation->effect"] = bucket(gap, (30, 90, 180, 365))
        else:
            out |= {"articles": str(m["n_articles"]), "excluded records": bucket(m["n_late"], (0, 3, 10, 20))}
        return out
    if R.kind(c11) == "joint":
        m = c11["meta"]
        return out | {"placement": m["placement"], "articles": str(m["n_fields"]), "marked citations": str(m["n_marked"]),
                      "leak outputs": str(m["n_leak_outputs"]), "court": m["court_level"]}
    if R.kind(c11) in ("tenure", "koleg", "multi_statute", "multi_tenure"):
        m = c11["meta"]
        out |= {"placement": m["placement"]}
        if m["placement"] == "after":
            out["excluded records"] = str(m["n_late"])
        if "relation" in m:
            out["relation"] = c11["relation"]
            # 20 test subjects also have a training family (19 on another relation, 1 on the same; docs/52)
            out["subject also in training"] = str(c11["subject"] in TRAIN_SUBJECTS)
        if isinstance(c11["gold"], dict):  # multi: by the count the file asks for
            out["count asked (C)"] = bucket(int(c11["gold"]["C"]), (1, 2, 3, 5))
        return out
    if R.kind(c11) in ("cited", "facts"):  # v1: the builder's own descriptors
        m = c11["meta"]
        out |= {"placement": m["placement"], "court": m["court_level"], "decided": f"{m['year'] // 10 * 10}s",
                "law kind": m["law_kind"]}
        if m["placement"] == "after":
            out |= {"excluded versions": bucket(m["n_late"], (1, 2, 3)), "named amendment is a record": str(m["amendment_shown"])}
        if "facts_tier" in m:
            out["dates of the excerpt in the gold window"] = m["facts_tier"]
        return out
    if R.kind(c11) == "statute":
        out["placement"] = "late record after cutoff" if c11["after_cutoff"] else "all records usable"
        if late:
            gap = (date.fromisoformat(late[0]["promulgated"]) - date.fromisoformat(c11["cutoff"])).days
            out["days cutoff->late"] = bucket(gap, (30, 180, 365, 1095))
            out["late in force on promulgation"] = str(late[0]["promulgated"] == late[0]["effective"])
        out["texts differ as shown"] = str(c11.get("shown_text_differs"))
        # where a later-promulgated version took effect earlier, the v0 gold follows the listing while the prompt
        # says "the latest one in force" (docs/50): report the families without that ambiguity
        listed = [r["id"] for r in c11["records"]]
        out["effective order = listed order"] = str([r["id"] for r in sorted(c11["records"], key=lambda r: r["effective"])] == listed)
        # cutoffs of the training files start in the 1960s: earlier decades are years no training file names
        decade = f"{int(c11['cutoff'][:4]) // 10 * 10}s"
        out["cutoff decade (order as listed)"] = decade if out["effective order = listed order"] == "True" else "(order differs)"
        if (c11.get("meta") or {}).get("probe"):
            out["probe"] = c11["meta"]["probe"]
    else:
        out["outcome"] = c11.get("outcome_class", "?")
        if late:
            out["ruling after model cutoff"] = str(late[0]["date"] > model_cutoff)
            gap = (date.fromisoformat(late[0]["date"]) - date.fromisoformat(c11["cutoff"])).days
            out["days cutoff->late"] = bucket(gap, (30, 180, 365, 1095))
    return out


def order(v):
    """The position of a record id (v3, F3, A3) among its article's records."""
    return int(v[1:]) if isinstance(v, str) and v[:1].isalpha() and v[1:].isdigit() else None


TRAIN_SUBJECTS = set()  # filled by report() for the TimeQA kinds


def report(folder, split, real, model_cutoff):
    cases = R.load_inputs(split, real)
    train = Path(real) / "tenure" / "train.jsonl"
    if split[:2] in ("rt", "mt") and not TRAIN_SUBJECTS and train.exists():
        TRAIN_SUBJECTS.update(c["subject"] for c in R.read(train))
    pred = predictions(folder, split)
    fams = defaultdict(dict)
    for i, c in cases.items():
        fams[c["family_id"]][c["variant"]] = (i, c)
    table = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # (condition, bucket) -> cell -> [wrong, n]
    direction = defaultdict(lambda: defaultdict(int))
    by_field = defaultdict(lambda: defaultdict(int))  # several outputs: which one is wrong
    for cells in fams.values():
        if set(cells) != set(CELLS) or not all(i in pred for i, _ in cells.values()):
            continue
        keys = [("all", "")] + sorted(conditions(cells["C11"][1], model_cutoff).items())
        for cell, (i, c) in cells.items():
            gold, got, leak = R.golds(c), pred[i] or {}, R.leak_values(c)
            wrong = any(got.get(f) != v for f, v in gold.items())
            for k in keys:
                table[k][cell][0] += wrong
                table[k][cell][1] += 1
            for f, v in gold.items():  # each wrong output, by what was answered instead
                if got.get(f) == v:
                    continue
                p, g = order(got.get(f)), order(v)
                kind = "unparsed" if pred[i] is None else "other" if p is None or g is None else "older" if p < g else "newer"
                if f in leak and got.get(f) == leak[f]:
                    kind = "leak value"
                direction[cell][kind] += 1
                if len(gold) > 1:
                    by_field[cell][f] += 1
    print(f"\n### {folder.name} / {split} ({table[('all', '')]['C00'][1]} families)\n")
    print("| condition | n | " + " | ".join(f"E_{c}" for c in CELLS) + " | E_C11 - E_C10 |")
    print("|---|---:|" + "---:|" * (len(CELLS) + 1))
    for (name, b), row in sorted(table.items(), key=lambda kv: (kv[0][0] != 'all', kv[0][0], -kv[1]['C00'][1])):
        rate = {c: 100 * row[c][0] / row[c][1] for c in CELLS}
        print(f"| {name} {b} | {row['C00'][1]} | " + " | ".join(f"{rate[c]:.1f}" for c in CELLS)
              + f" | {rate['C11'] - rate['C10']:+.1f} |")
    print("\nwrong outputs by kind: " + "; ".join(f"{c}: " + ", ".join(f"{k} {v}" for k, v in sorted(direction[c].items()))
                                                 for c in CELLS if direction[c]))
    if by_field:
        print("wrong outputs by question: " + "; ".join(f"{c}: " + ", ".join(f"{k} {v}" for k, v in sorted(by_field[c].items()))
                                                        for c in CELLS if by_field[c]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--split", default="rs-test")
    p.add_argument("--real", type=Path, default=Path("data/processed/real"))
    p.add_argument("--model-cutoff", default="2023-12-31", help="the evaluated model's knowledge cutoff (appeals)")
    args = p.parse_args(argv)
    for folder in args.folders:
        if (folder / args.split / "replies.jsonl").exists():
            report(folder, args.split, args.real, args.model_cutoff)


if __name__ == "__main__":
    main()

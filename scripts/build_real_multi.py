"""SOOK-Real multi: four questions over the real records of one statute article or one TimeQA subject (CPU).

  python scripts/build_real_multi.py [--real data/processed/real]
  python scripts/build_real_multi.py --validate data/processed/real

Every other SOOK-Real task asks one thing, which record applies, so deciding what the cutoff excludes and answering
are one act. Here a file carries four questions over the same records (docs/50):
  A  now    the record that applies at the query time
  B  then   the record that applied at an earlier time, which neither the toggled records nor the cutoff touch
  C  count  how many records had taken effect (statute) or started (tenure) by the query time
  D  prev   the record that applied immediately before the one in A ("none" when there is none)
The families, their records, the query time and the cutoff are those of the statute (docs/46) and tenure (docs/49)
tasks, read from their built files, so this needs no other source. Added here: the earlier time of B, drawn with a
fixed seed, and the golds, computed by the stated rule. The toggled records change A, C and D and leave B as it was:
an answer has to revise three outputs and keep one. Questions are templated; the records are real.
"""
import argparse
from collections import Counter
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from sook.lm import real as R  # noqa: E402

SOURCES = {"multi_statute": "statute", "multi_tenure": "tenure"}
USABLE = {"statute": "promulgated", "tenure": "start"}  # the date the cutoff is compared with
STARTS = {"statute": "effective", "tenure": "start"}  # the date from which a record applies
CAPS = {"train": 2000, "dev": 400, "test": 1500}
FIELDS = ("A", "B", "C", "D")


def answers(records, cutoff, target, then, base):
    """{A, B, C, D} by the stated rule over `records` (see the module text); None for a question without an answer
    that is not D."""
    usable = [r for r in records if cutoff is None or r[USABLE[base]] <= cutoff]
    key = STARTS[base]
    live = sorted((r for r in usable if r[key] <= target), key=lambda r: r[key])
    past = sorted((r for r in usable if r[key] <= then), key=lambda r: r[key])
    return {"A": live[-1]["id"] if live else None, "B": past[-1]["id"] if past else None, "C": str(len(live)),
            "D": live[-2]["id"] if len(live) > 1 else "none"}


def earlier_times(records, kept, target, base, rng):
    """One candidate time per kept record, inside the span in which it is the latest record to have started and
    before the query time, in random order."""
    key = STARTS[base]
    order = sorted(records, key=lambda r: r[key])
    out = []
    for i, r in enumerate(order):
        if r["id"] not in kept:
            continue
        nxt = order[i + 1][key] if i + 1 < len(order) else None
        if base == "statute":
            lo = date.fromisoformat(r[key])
            hi = min(date.fromisoformat(x) for x in (nxt, target) if x) - timedelta(days=1)
            if hi >= lo:
                out.append((lo + timedelta(days=rng.randint(0, (hi - lo).days))).isoformat())
        else:
            lo, hi = int(r[key]), min(int(x) for x in (nxt, target) if x) - 1
            if hi >= lo:
                out.append(str(rng.randint(lo, hi)))
    rng.shuffle(out)
    return out


def family(cells, task, family_id, rng):
    """The four multi cases of one source family, or the reason it is left out."""
    base = SOURCES[task]
    full, c10 = cells["C11"], cells["C10"]
    kept = [r["id"] for r in c10["records"]]
    if [r for r in full["records"] if r["id"] in kept] != c10["records"] or cells["C00"]["records"] != c10["records"]:
        return "cells_do_not_share_records"
    starts = [r[STARTS[base]] for r in full["records"]]
    if len(set(starts)) != len(starts):
        return "two_records_start_together"
    cutoff, target, after = full["cutoff"], full["target"], bool(full["after_cutoff"])
    plan = {"C00": (c10["records"], None), "C01": (full["records"], None), "C10": (c10["records"], cutoff),
            "C11": (full["records"], cutoff)}
    then = next((t for t in earlier_times(full["records"], set(kept), target, base, rng)
                 if len({answers(rec, cut, target, t, base)["B"] for rec, cut in plan.values()} - {None}) == 1
                 and all(answers(rec, cut, target, t, base)["B"] for rec, cut in plan.values())), None)
    if then is None:
        return "no_earlier_time_that_stays_fixed"
    gold = {cell: answers(rec, cut, target, then, base) for cell, (rec, cut) in plan.items()}
    if any(gold[cell]["A"] != cells[cell]["gold"] for cell in plan):
        return "rule_disagrees_with_source"
    if gold["C01"]["A"] == gold["C00"]["A"] or gold["C11"] != gold["C01" if not after else "C10"]:
        return "toggled_records_do_not_decide"
    meta = {"placement": "after" if after else "before", "n_records": len(full["records"]),
            "n_late": len(full["records"]) - len(kept) if after else 0, **(full.get("meta") or {})}
    for k in ("law", "shown_text_differs"):
        if k in full:
            meta[k] = full[k]
    keep = ("article", "target") if base == "statute" else ("subject", "relation", "target")
    out = []
    for cell, (records, cut) in plan.items():
        late = [r["id"] for r in records if cut is not None and r[USABLE[base]] > cut]
        leak = {f: gold["C01"][f] for f in FIELDS if gold["C01"][f] != gold[cell][f]} if late else {}
        c = {"case_id": f"{family_id}-{cell}", "family_id": family_id, "variant": cell, "task": task,
             **{k: full[k] for k in keep}, "then": then, "cutoff": cut, "after_cutoff": after, "records": records,
             "late_records": late, "gold": gold[cell], "leak_answer": leak or None, "meta": meta,
             "source_family": full["family_id"]}
        c["text"] = R.text(c)
        c["answer"] = json.dumps({"versions": gold[cell], "decisions": {}})
        out.append(c)
    return out


def validate(folder):
    """Errors of the built multi files (the tasks that are present)."""
    errors = []
    for task, base in SOURCES.items():
        for split in ("train", "dev", "test") if (folder / task).exists() else ():
            fams = {}
            for c in R.read(folder / task / f"{split}.jsonl"):
                fams.setdefault(c["family_id"], {})[c["variant"]] = c
                if R.text(c) != c["text"]:
                    errors.append(f"{c['case_id']}: text is not the rendering of the case")
                if answers(c["records"], c["cutoff"], c["target"], c["then"], base) != c["gold"]:
                    errors.append(f"{c['case_id']}: the stated rule does not give the gold")
                if R.late_records(c) != c["late_records"]:
                    errors.append(f"{c['case_id']}: late records {c['late_records']} but dates give {R.late_records(c)}")
                if c["then"] >= c["target"]:
                    errors.append(f"{c['case_id']}: the earlier time is not earlier")
            for fid, cs in fams.items():
                if set(cs) != set(R.CELLS):
                    errors.append(f"{fid}: cells {sorted(cs)}")
                    continue
                g = {k: cs[k]["gold"] for k in cs}
                if len({g[k]["B"] for k in g}) != 1:
                    errors.append(f"{fid}: B moves between cells")
                if any(g["C01"][f] == g["C00"][f] for f in ("A", "C", "D")):
                    errors.append(f"{fid}: a toggled record leaves A, C or D as it was")
                after = cs["C11"]["after_cutoff"]
                if g["C11"] != g["C10" if after else "C01"] or g["C10"] != g["C00"]:
                    errors.append(f"{fid}: golds do not fit the placement")
                if bool(cs["C11"]["leak_answer"]) != after or (after and set(cs["C11"]["leak_answer"]) != {"A", "C", "D"}):
                    errors.append(f"{fid}: leak outputs")
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--real", type=Path, default=ROOT / "data/processed/real")
    ap.add_argument("--seed", type=int, default=911)
    ap.add_argument("--validate", type=Path, help="check a built folder and exit")
    args = ap.parse_args(argv)
    if args.validate:
        errors = validate(args.validate)
        print("\n".join(errors[:20]) or "no errors")
        raise SystemExit(bool(errors))
    for task, base in SOURCES.items():
        folder = args.real / task
        folder.mkdir(parents=True, exist_ok=True)
        source = json.loads((args.real / base / "manifest.json").read_text(encoding="utf-8"))
        manifest = {"task": task, "source": base, "source_files": source.get("files"), "seed": args.seed, "caps": CAPS,
                    "dropped": {}, "splits": {}, "files": {}}
        for split in ("train", "dev", "test"):
            fams = {}
            for c in R.read(args.real / base / f"{split}.jsonl"):
                fams.setdefault(c["family_id"], {})[c["variant"]] = c
            rng = Random(f"sook-real-multi/{args.seed}/{task}/{split}")
            ids = sorted(f for f, cs in fams.items() if set(cs) == set(R.CELLS))
            rng.shuffle(ids)
            built, dropped = [], Counter()
            for fid in ids:
                if len(built) == CAPS[split]:
                    break
                fam = family(fams[fid], task, f"real-{task}-{split}-{len(built) + 1:05d}", rng)
                if isinstance(fam, str):
                    dropped[fam] += 1
                else:
                    built.append(fam)
            out = [c for fam in built for c in fam]
            body = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in out)
            (folder / f"{split}.jsonl").write_text(body, encoding="utf-8")
            meta = [fam[3]["meta"] for fam in built]
            manifest["files"][f"{split}.jsonl"] = hashlib.sha256(body.encode()).hexdigest()
            manifest["dropped"][split] = dict(dropped)
            manifest["splits"][split] = {
                "families": len(built), "cases": len(out), "placement": dict(Counter(m["placement"] for m in meta)),
                "n_records": dict(sorted(Counter(m["n_records"] for m in meta).items())),
                "count_gold_C11": dict(sorted(Counter(fam[3]["gold"]["C"] for fam in built).items(), key=lambda kv: int(kv[0]))),
                "prev_none_C11": sum(fam[3]["gold"]["D"] == "none" for fam in built)}
        (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(task, {s: (v["families"], v["cases"]) for s, v in manifest["splits"].items()},
              {s: h[:12] for s, h in manifest["files"].items()}, flush=True)
    errors = validate(args.real)
    print("validation:", "\n".join(errors[:20]) or "no errors")
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()

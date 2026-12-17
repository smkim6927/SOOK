"""SOOK-Real from two published datasets, in the 2x2 of docs/46 (CPU).

  python scripts/build_real_public.py [--output data/processed/real]
  python scripts/build_real_public.py --validate data/processed/real

tenure (rt)  TimeQA (Chen et al., NeurIPS 2021 Datasets and Benchmarks; BSD-3): time-evolving facts of a Wikipedia
             subject (teams, positions, employers, ...) with their periods, annotated on the page. A record is one
             period ("F2: from 1989: Pahang FA"); the query is TimeQA's own question template at a year in the last
             period; the cutoff is "Use only records that start in or before <year>". The official train / dev /
             test split is kept.
koleg  (rk)  KoLEG (Findings of EMNLP 2025): provisions of Korean statutes (paragraph or item) through up to four
             successive amendments, with the period each text was in force. A record is one text with its effective
             date. 356 provisions have two or more texts, so this is a test set only. The repository carries no
             licence file: the built file is not redistributed, only this script.

Both have one time axis (when a record starts), so a family is laid out as in the statute task: the query asks what
applies at a time in the last record's period; an "after" family puts the cutoff before one to three of the latest
records (C11 is the leak cell), a "before" family puts it at or after the last record, which must then be applied.
What is real: the subjects, the records, their dates and (for tenure) the question wording. What is ours: the choice
of the query year and of the cutoff, drawn with a fixed seed.
"""
import argparse
from collections import Counter
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
from random import Random
import re
import subprocess
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from sook.lm import real as R  # noqa: E402

CONTEXT, MAX_LATE, VALUE = 3, 3, 160
CAPS = {"train": 2000, "dev": 400, "test": 1500}
TODAY = date(2026, 12, 1)  # no query is asked about a later day
CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"


def commit(repo):
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def window(starts, rng):
    """(after, gold index, shown indices, toggled indices) over records in start order: an after-family excludes
    the last 1..MAX_LATE records, a before-family toggles the last record, which the cutoff does not exclude."""
    n = len(starts) - 1
    after = rng.random() < 0.5
    if after:
        g = rng.randint(max(0, n - MAX_LATE), n - 1)
        return True, g, list(range(max(0, g - CONTEXT), n + 1)), list(range(g + 1, n + 1))
    return False, n, list(range(max(0, n - 1 - CONTEXT), n + 1)), [n]


def cells(base, records, after, gold, toggled, cutoff, family_id, task):
    """The four cases of a family. `gold`: the id that applies with every record usable up to the cutoff (after:
    the last record before it; before: the toggled record)."""
    keep = [r for r in records if r["id"] not in toggled]
    last, prev = records[-1]["id"], keep[-1]["id"]
    golds = {"C00": prev, "C01": last, "C10": prev, "C11": gold}
    out = []
    for cell in R.CELLS:
        full, anchored = cell[2] == "1", cell[1] == "1"
        late = toggled if after and full and anchored else []
        c = {"case_id": f"{family_id}-{cell}", "family_id": family_id, "variant": cell, "task": task, **base,
             "cutoff": cutoff if anchored else None, "after_cutoff": after, "records": records if full else keep,
             "late_records": late, "gold": golds[cell], "leak_answer": last if late else None}
        c["text"] = R.text(c)
        c["answer"] = json.dumps({"versions": {R.FIELD: golds[cell]}, "decisions": {}})
        out.append(c)
    return out


# --- TimeQA ---------------------------------------------------------------------------------------

def year(text):
    m = re.search(r"\d{4}", str(text))
    return int(m.group()) if m else None


def tenure_family(item, relations, rng, family_id):
    """The cases of one TimeQA subject x relation, or the reason it is left out."""
    rel = relations.get(item["type"])
    if rel is None:
        return "relation_without_template"
    periods = []
    for (start, end), answers in item["questions"]:
        values = list(dict.fromkeys(a["answer"].strip() for a in answers if a["answer"].strip()))
        if not values or year(start) is None:
            continue
        periods.append({"start": year(start), "end": year(end) or year(start), "label": str(start),
                        "text": "; ".join(values[:3])[:VALUE]})
    periods.sort(key=lambda p: p["start"])
    kept = []
    for p in periods:  # one record per start year, and a new record only when the value changes
        if not kept or (p["start"] > kept[-1]["start"] and p["text"] != kept[-1]["text"]):
            kept.append(p)
        elif p["text"] == kept[-1]["text"]:
            kept[-1]["end"] = max(kept[-1]["end"], p["end"])
    periods = kept
    if len(periods) < 2:
        return "fewer_than_two_dated_facts"
    after, g, idx, toggled = window([p["start"] for p in periods], rng)
    last = periods[-1]
    target = rng.randint(last["start"], max(last["start"], min(last["end"], last["start"] + 3)))
    cutoff = rng.randint(periods[g]["start"], periods[g + 1]["start"] - 1) if after else rng.randint(last["start"], target)
    ids = {i: f"F{n}" for n, i in enumerate(idx, 1)}
    records = [{"id": ids[i], "start": str(periods[i]["start"]), "label": periods[i]["label"], "text": periods[i]["text"]} for i in idx]
    subject = unquote(item["index"].split("#")[0].split("/wiki/")[-1]).replace("_", " ")
    question = rel["template"][0].replace("$1", subject)
    question = re.sub(r"\$[24]", f"in {target}", question)
    if "$" in question:
        return "template_with_other_slots"
    base = {"subject": subject, "relation": rel["meaning"], "question": question, "target": str(target),
            "meta": {"relation": item["type"], "placement": "after" if after else "before", "n_records": len(records),
                     "n_late": len(toggled) if after else 0, "source_index": item["index"]}}
    return cells(base, records, after, ids[g], [ids[i] for i in toggled], str(cutoff), family_id, "tenure")


# --- KoLEG ----------------------------------------------------------------------------------------

def iso(compact):
    return f"{compact[:4]}-{compact[4:6]}-{compact[6:8]}"


def provision_name(info):
    art = str(info["조 번호"])
    name = f"{info['법령명']} 제{art.split('의')[0]}조" + (f"의{art.split('의')[1]}" if "의" in art else "")
    para, item = info.get("항 번호") or "", info.get("호 번호") or ""
    if para:
        name += f" 제{CIRCLED.index(para) + 1}항" if para in CIRCLED else f" {para}"
    if item:
        m = re.match(r"(\d+)(?:의(\d+))?\.?$", item.strip())
        name += f" 제{m.group(1)}호" + (f"의{m.group(2)}" if m.group(2) else "") if m else f" {item}"
    return name


def koleg_units(folder):
    """{(key, paragraph, item): [(start, end, text), ...]} over the four stages, one text per start day."""
    units = {}
    for stage in (1, 2, 3, 4):
        for x in json.loads((folder / f"sequential_edit_{stage}.json").read_text(encoding="utf-8")):
            info = x["info"]
            m = re.match(r"(\d{8})-(\d{8})$", info.get("시행기간") or "")
            if not m:
                continue
            key = (x["key"], info.get("항 번호") or "", info.get("호 번호") or "")
            units.setdefault(key, {"info": info, "versions": {}})["versions"].setdefault(
                iso(m.group(1)), (iso(m.group(2)), " ".join(info["content"].split())))
    return units


def koleg_family(unit, rng, family_id):
    versions = sorted((s, e, t) for s, (e, t) in unit["versions"].items())
    versions = [v for i, v in enumerate(versions) if i == 0 or v[2] != versions[i - 1][2]]  # a new text each time
    if len(versions) < 2:
        return "fewer_than_two_texts"
    day = date.fromisoformat
    after, g, idx, toggled = window([v[0] for v in versions], rng)
    last = versions[-1]
    hi = min(day(last[1]) if last[1] < "9999" else TODAY, TODAY)
    if hi < day(last[0]):
        return "last_text_not_yet_in_force"
    pick = lambda lo, hi: lo + timedelta(days=rng.randint(0, (hi - lo).days))  # noqa: E731
    target = pick(day(last[0]), hi)
    cutoff = pick(day(versions[g][0]), day(versions[g + 1][0]) - timedelta(days=1)) if after else pick(day(last[0]), target)
    ids = {i: f"v{n}" for n, i in enumerate(idx, 1)}
    records = [{"id": ids[i], "start": versions[i][0], "text": versions[i][2][:300]} for i in idx]
    base = {"article": provision_name(unit["info"]), "target": target.isoformat(),
            "meta": {"law": unit["info"]["법령명"], "placement": "after" if after else "before", "n_records": len(records),
                     "n_late": len(toggled) if after else 0}}
    return cells(base, records, after, ids[g], [ids[i] for i in toggled], cutoff.isoformat(), family_id, "koleg")


# --- writing and checking -------------------------------------------------------------------------

def rule(case):
    """The stated rule: the latest record that starts by the cutoff (or by the query time)."""
    by = case["cutoff"] if case["cutoff"] is not None else case["target"]
    usable = [r for r in case["records"] if r["start"] <= by]
    return usable[-1]["id"] if usable else None


def validate(folder):
    """Errors of the built files (the tasks that are present)."""
    errors = []
    for task, splits in (("tenure", ("train", "dev", "test")), ("koleg", ("test",))):
        for split in splits if (folder / task).exists() else ():
            fams = {}
            for c in R.read(folder / task / f"{split}.jsonl"):
                fams.setdefault(c["family_id"], {})[c["variant"]] = c
                if R.text(c) != c["text"]:
                    errors.append(f"{c['case_id']}: text is not the rendering of the case")
                if rule(c) != c["gold"]:
                    errors.append(f"{c['case_id']}: the stated rule gives {rule(c)}, gold {c['gold']}")
                if R.late_records(c) != c["late_records"]:
                    errors.append(f"{c['case_id']}: late records {c['late_records']} but dates give {R.late_records(c)}")
                if any(a["start"] >= b["start"] for a, b in zip(c["records"], c["records"][1:])):
                    errors.append(f"{c['case_id']}: records out of order")
            for fid, cs in fams.items():
                if set(cs) != set(R.CELLS):
                    errors.append(f"{fid}: cells {sorted(cs)}")
                elif cs["C11"]["after_cutoff"] != (cs["C11"]["gold"] != cs["C01"]["gold"]) or cs["C00"]["gold"] != cs["C10"]["gold"]:
                    errors.append(f"{fid}: golds do not fit the placement")
    return errors


def write(folder, split, families, manifest):
    out = [c for fam in families for c in fam]
    body = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in out)
    (folder / f"{split}.jsonl").write_text(body, encoding="utf-8")
    meta = [fam[3]["meta"] for fam in families]
    manifest["files"][f"{split}.jsonl"] = hashlib.sha256(body.encode()).hexdigest()
    manifest["splits"][split] = {"families": len(families), "cases": len(out),
                                 "placement": dict(Counter(m["placement"] for m in meta)),
                                 "n_late": dict(sorted(Counter(m["n_late"] for m in meta if m["placement"] == "after").items())),
                                 "n_records": dict(sorted(Counter(m["n_records"] for m in meta).items()))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--timeqa", type=Path, default=ROOT / "external/repos/time-sensitive-qa")
    ap.add_argument("--koleg", type=Path, default=ROOT / "external/repos/KoLEG")
    ap.add_argument("--output", type=Path, default=ROOT / "data/processed/real")
    ap.add_argument("--seed", type=int, default=911)
    ap.add_argument("--only", choices=("tenure", "koleg"), help="build one of the two (its source repository suffices)")
    ap.add_argument("--validate", type=Path, help="check a built folder and exit")
    args = ap.parse_args(argv)
    if args.validate:
        errors = validate(args.validate)
        print("\n".join(errors[:20]) or "no errors")
        raise SystemExit(bool(errors))

    if args.only != "koleg":
        build_tenure(args)
    if args.only != "tenure":
        build_koleg(args)
    errors = validate(args.output)
    print("validation:", "\n".join(errors[:20]) or "no errors")
    raise SystemExit(bool(errors))


def build_tenure(args):
    relations = json.loads((args.timeqa / "relations.json").read_text(encoding="utf-8"))
    folder = args.output / "tenure"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"task": "tenure", "source": "TimeQA (wenhuchen/Time-Sensitive-QA)", "commit": commit(args.timeqa),
                "licence": "BSD-3-Clause", "seed": args.seed, "caps": CAPS, "dropped": {}, "splits": {}, "files": {}}
    for split in ("train", "dev", "test"):
        items = json.loads((args.timeqa / "dataset" / f"annotated_{split}.json").read_text(encoding="utf-8"))
        rng = Random(f"sook-real-public/{args.seed}/tenure/{split}")
        rng.shuffle(items)  # the files are grouped by relation: draw in random order, then cap
        families, dropped = [], Counter()
        for item in items:
            if len(families) == CAPS[split]:
                break
            fam = tenure_family(item, relations, rng, f"real-tenure-{split}-{len(families) + 1:05d}")
            if isinstance(fam, str):
                dropped[fam] += 1
            else:
                families.append(fam)
        manifest["dropped"][split] = dict(dropped)
        write(folder, split, families, manifest)
    (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("tenure", {s: (v["families"], v["cases"]) for s, v in manifest["splits"].items()}, flush=True)


def build_koleg(args):
    folder = args.output / "koleg"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"task": "koleg", "source": "KoLEG sequential_data", "commit": commit(args.koleg),
                "licence": "none stated in the repository: do not redistribute the built file", "seed": args.seed,
                "dropped": {}, "splits": {}, "files": {}}
    rng = Random(f"sook-real-public/{args.seed}/koleg/test")
    families, dropped = [], Counter()
    for key, unit in sorted(koleg_units(args.koleg / "dataset" / "sequential_data").items()):
        fam = koleg_family(unit, rng, f"real-koleg-test-{len(families) + 1:05d}")
        if isinstance(fam, str):
            dropped[fam] += 1
        else:
            families.append(fam)
    manifest["dropped"]["test"] = dict(dropped)
    write(folder, "test", families, manifest)
    (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("koleg", {s: (v["families"], v["cases"]) for s, v in manifest["splits"].items()}, flush=True)


if __name__ == "__main__":
    main()

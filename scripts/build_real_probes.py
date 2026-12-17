"""SOOK-Real probes: the same real records under a moved cutoff, shifted dates, the other date of a record, or
beside many other articles (CPU; docs/52).

  python scripts/build_real_probes.py [--real data/processed/real]
  python scripts/build_real_probes.py --validate data/processed/real

A trained model that is right on the test sets may follow the stated rule or a regularity of the files it saw.
Each probe changes one thing in a built family and recomputes every gold by the stated rule:

  stay      the cutoff moves without crossing the date of any record            -> every gold as before
  cross     the cutoff moves across the dates of the toggled records            -> the family changes sides
  shiftin   every date of the file moves by the same number of years, inside the range of the training files
  shiftout  the same, to years later than any training file                     -> every gold as before
  role      a statute family at a cutoff X with promulgated <= X < effective for its newest version, written
            twice: "X까지 공포된 기록만" (that version may be used) and "X까지 시행된 기록만" (it may not)
  long      a statute family beside 3, 9 or 19 other articles of the same law; the cutoff holds for all of them

stay, cross and the shifts are written next to the test file of their kind (statute, tenure, multi_statute,
multi_tenure) as <probe>.jsonl; role and long are kinds of their own with train, dev and test files. Records are
real; a probe edits the cutoff sentence, the dates (shifts only) or the layout (long only). The shifts change the
dates in the headers of the records, not dates quoted inside a statute's text.
"""
import argparse
from collections import Counter
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
from random import Random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from sook.lm import real as R  # noqa: E402

BASE = {"statute": "law", "role": "law", "long": "law", "multi_statute": "law", "tenure": "year", "multi_tenure": "year"}
MOVED = ("statute", "tenure", "multi_statute", "multi_tenure")  # kinds that get stay, cross and the shifts
CAP = 400  # families per probe file
CAPS = {"train": 2000, "dev": 400, "test": 1500}  # role and long
LONG_SIZES = (4, 10, 20)  # articles in a long file
LONG_TEXT = 60  # characters of a version shown in a long file
LONG_RECORDS = 3  # versions per other article at most (its latest)
FIELDS = "ABCDEFGHIJKLMNOPQRST"


# --- the stated rules ------------------------------------------------------------------------------

def usable_key(case):
    return case.get("basis") or ("promulgated" if BASE[R.kind(case)] == "law" else "start")


def applies(records, target, start):
    """The record in force at `target`: among those that start by then, the latest as listed."""
    live = [r for r in records if r[start] <= target]
    return live[-1] if live else None


def solve(case, records, cutoff):
    """The gold of `case` over `records` under `cutoff` (None: no constraint), by its kind's stated rule; None when
    a question has no answer."""
    k, key = R.kind(case), usable_key(case)
    start = "effective" if BASE[k] == "law" else "start"
    usable = [r for r in records if cutoff is None or r[key] <= cutoff]
    if k == "long":
        usable = [r for r in usable if r["field"] == case["asked"]]
    if k.startswith("multi"):
        live = [r for r in usable if r[start] <= case["target"]]
        then = applies(usable, case["then"], start)
        if not live or then is None:
            return None
        return {"A": live[-1]["id"], "B": then["id"], "C": str(len(live)), "D": live[-2]["id"] if len(live) > 1 else "none"}
    best = applies(usable, case["target"], start)
    return None if best is None else best["id"]


def ordered(records, k):
    """Whether the records are listed in the order they take effect (else two readings of the rule can part)."""
    if k == "long":
        return all(ordered([r for r in records if r["field"] == f], "statute") for f in {r["field"] for r in records})
    starts = [r["effective" if BASE[k] == "law" else "start"] for r in records]
    usable = [r["promulgated" if BASE[k] == "law" else "start"] for r in records]
    return starts == sorted(starts) and usable == sorted(usable) and len(set(starts)) == len(starts)


def family(c11, toggled, family_id, meta):
    """The four cells of a family from its full case (`c11`: every record, the cutoff) and the ids of its toggled
    records; or the reason it is not a 2x2 family."""
    k = R.kind(c11)
    kept = [r for r in c11["records"] if r["id"] not in toggled]
    if not ordered(c11["records"], k):
        return "records_not_in_order"
    key = usable_key(c11)
    late = {r["id"] for r in c11["records"] if r[key] > c11["cutoff"]}
    if late & set(toggled) not in (set(), set(toggled)):
        return "cutoff_splits_the_toggled_records"
    after = bool(late & set(toggled))
    plan = {"C00": (kept, None), "C01": (c11["records"], None), "C10": (kept, c11["cutoff"]), "C11": (c11["records"], c11["cutoff"])}
    gold = {cell: solve(c11, rec, cut) for cell, (rec, cut) in plan.items()}
    if any(g is None for g in gold.values()):
        return "a_cell_has_no_answer"
    if gold["C01"] == gold["C00"] or gold["C10"] != gold["C00"] or gold["C11"] != gold["C10" if after else "C01"]:
        return "golds_do_not_fit_a_2x2"
    multi = isinstance(gold["C11"], dict)
    out = []
    for cell, (records, cut) in plan.items():
        c = {key_: v for key_, v in c11.items() if key_ not in ("gold_version_id", "answer", "cutoff_placement", "source_family")}
        c.update(case_id=f"{family_id}-{cell}", family_id=family_id, variant=cell, cutoff=cut, records=records,
                 gold=gold[cell], meta={**meta, "placement": "after" if after else "before"})
        c["after_cutoff"] = after if k != "statute" else after and cell == "C11"  # statute files flag the leak cell only
        c["late_records"] = R.late_records(c)
        free = solve(c11, records, None)  # the answer if the late records of this cell were used
        if multi:
            leak = {f: v for f, v in free.items() if v != gold[cell][f]} if c["late_records"] else {}
        else:
            leak = free if c["late_records"] and free != gold[cell] else None
        c["leak_answer"] = leak or None
        c["text"] = R.text(c)
        out.append(c)
    return out


def source_families(path):
    fams = {}
    for c in R.read(path):
        fams.setdefault(c["family_id"], {})[c["variant"]] = c
    return {f: cs for f, cs in sorted(fams.items()) if set(cs) == set(R.CELLS)}


def toggled_of(cells):
    kept = {r["id"] for r in cells["C10"]["records"]}
    return [r["id"] for r in cells["C11"]["records"] if r["id"] not in kept]


# --- dates -----------------------------------------------------------------------------------------

def step(value, n):
    """A date n days later (ISO) or n years later (a year)."""
    if len(value) == 4:
        return f"{int(value) + n:04d}"
    return (date.fromisoformat(value) + timedelta(days=n)).isoformat()


def span(a, b):
    """Days (ISO) or years between two dates."""
    return int(b) - int(a) if len(a) == 4 else (date.fromisoformat(b) - date.fromisoformat(a)).days


def pick(lo, hi, rng, avoid=None):
    """A date in [lo, hi] other than `avoid`; None when there is none."""
    choices = [n for n in range(span(lo, hi) + 1) if step(lo, n) != avoid] if span(lo, hi) < 400 else None
    if choices is None:  # a long range: draw until the date differs
        while True:
            d = step(lo, rng.randrange(span(lo, hi) + 1))
            if d != avoid:
                return d
    return step(lo, rng.choice(choices)) if choices else None


def moved_cutoff(cells, probe, rng):
    """The cutoff of the probe family, or the reason there is none. stay: same side of every record's date;
    cross: the other side of the toggled records' dates and of no other record's."""
    c11, key = cells["C11"], usable_key(cells["C11"])
    toggled = set(toggled_of(cells))
    dates = sorted({r[key] for r in c11["records"]})
    x, target = c11["cutoff"], c11["target"]
    if probe == "stay":
        lo = max((d for d in dates if d <= x), default=None)
        nxt = min((d for d in dates if d > x), default=None)
        hi = step(nxt, -1) if nxt is not None else target
    else:
        t = sorted(r[key] for r in c11["records"] if r["id"] in toggled)
        others = sorted(r[key] for r in c11["records"] if r["id"] not in toggled)
        if x < t[0]:  # after -> before: from the last toggled date on
            nxt = min((d for d in others if d > t[-1]), default=None)
            lo, hi = t[-1], step(nxt, -1) if nxt is not None else target
        else:  # before -> after: from the last other date up to the day before the first toggled date
            lo, hi = max((d for d in others if d < t[0]), default=None), step(t[0], -1)
    if lo is None or span(lo, hi) < 0:
        return "no_room_for_the_cutoff"
    return pick(lo, hi, rng, avoid=x) or "no_room_for_the_cutoff"


def years_of(case):
    k = R.kind(case)
    values = [case["target"], case["cutoff"]] + ([case["then"]] if "then" in case else [])
    for r in case["records"]:
        values += [r["promulgated"], r["effective"]] if BASE[k] == "law" else [r["start"]]
    return [int(v[:4]) for v in values if v]


def shift_date(value, n):
    if len(value) == 4:
        return f"{int(value) + n:04d}"
    y, m, d = (int(x) for x in value.split("-"))
    return f"{y + n:04d}-{m:02d}-{28 if (m, d) == (2, 29) else d:02d}"  # no leap day to keep


def shifted(case, n):
    """`case` with every date n years later: record headers, query time, earlier time, cutoff."""
    c = json.loads(json.dumps(case))
    law = BASE[R.kind(c)] == "law"
    for r in c["records"]:
        if law:
            r["promulgated"], r["effective"] = shift_date(r["promulgated"], n), shift_date(r["effective"], n)
        else:
            r["label"] = r["label"][:-4] + shift_date(r["label"][-4:], n)
            r["start"] = shift_date(r["start"], n)
    if "question" in c:  # tenure: the question ends "... in <year>?"
        if not c["question"].endswith(f" in {c['target']}?"):
            return None
        c["question"] = c["question"][:-len(c["target"]) - 1] + shift_date(c["target"], n) + "?"
    for k in ("target", "then", "cutoff"):
        if c.get(k):
            c[k] = shift_date(c[k], n)
    return c


def shift_years(cells, probe, bounds, rng):
    ys = years_of(cells["C11"])
    if probe == "shiftout":
        return bounds[1] - min(ys) + rng.randint(1, 10)
    ok = [n for n in range(-15, 16) if abs(n) >= 3 and bounds[0] <= min(ys) + n and max(ys) + n <= bounds[1]]
    return rng.choice(ok) if ok else None


# --- the probes --------------------------------------------------------------------------------------

def moved_family(cells, probe, rng, family_id, bounds=None):
    c11 = dict(cells["C11"])
    meta = {**(c11.get("meta") or {}), "probe": probe, "origin": c11["family_id"]}
    if probe in ("stay", "cross"):
        cutoff = moved_cutoff(cells, probe, rng)
        if cutoff.startswith("no_"):
            return cutoff
        c11["cutoff"] = cutoff
    else:
        n = shift_years(cells, probe, bounds, rng)
        c11 = None if n is None else shifted(c11, n)
        if c11 is None:
            return "no_shift_fits"
        meta["years"] = n
    fam = family(c11, toggled_of(cells), family_id, meta)
    if isinstance(fam, str):
        return fam
    same = all(c["gold"] == cells[c["variant"]]["gold"] for c in fam)
    if probe == "cross" and fam[3]["gold"] == cells["C11"]["gold"]:
        return "crossing_changes_nothing"
    if probe != "cross" and not same:
        return "gold_moved"
    return fam


def role_families(cells, rng, family_id):
    """Twin families of one statute family: the same file and cutoff, the cutoff naming either date."""
    c11, toggled = cells["C11"], toggled_of(cells)
    new = next(r for r in c11["records"] if r["id"] == toggled[0])
    old = next((r for r in c11["records"] if r["id"] == cells["C00"]["gold"]), None)
    if len(toggled) != 1 or old is None or new["effective"] > c11["target"]:
        return "not_a_single_toggled_version_in_force"
    lo, hi = max(new["promulgated"], old["effective"]), step(new["effective"], -1)
    if span(lo, hi) < 0:
        return "no_day_between_promulgation_and_effect"
    cutoff = pick(lo, hi, rng)
    out = []
    for basis in ("promulgated", "effective"):
        base = {k: v for k, v in c11.items() if k != "kind"}
        base.update(task="role", basis=basis, cutoff=cutoff)
        meta = {"basis": basis, "origin": c11["family_id"], "twin": family_id, "law": c11["law"]}
        fam = family(base, toggled, f"{family_id}-{basis[:3]}", meta)
        if isinstance(fam, str):
            return fam
        out.append(fam)
    if out[0][3]["gold"] == out[1][3]["gold"]:
        return "the_two_dates_give_one_answer"
    return out


def long_family(cells, others, size, family_id):
    """A statute family beside `size` - 1 other articles of its law (each: its latest versions as built)."""
    c11 = cells["C11"]
    order = [c11] + others[:size - 1]
    order.sort(key=lambda c: c["article_key"])
    articles, records, toggled, asked = [], [], [], None
    for field, src in zip(FIELDS, order, strict=False):
        mine = src is c11
        rows = src["records"] if mine else src["records"][-LONG_RECORDS:]
        for n, r in enumerate(rows, 1):
            text = " ".join(r["text"].split())
            text = text if len(text) <= LONG_TEXT else text[:LONG_TEXT] + "…"
            records.append({**r, "id": f"{field}{n}", "field": field, "text": text})
            if mine and r["id"] in toggled_of(cells):
                toggled.append(f"{field}{n}")
        articles.append({"field": field, "article": src["article"]})
        asked = field if mine else asked
    base = {k: v for k, v in c11.items() if k not in ("kind", "article", "article_key", "shown_text_differs")}
    base.update(task="long", records=records, articles=articles, asked=asked)
    meta = {"origin": c11["family_id"], "law": c11["law"], "n_articles": size, "n_records": len(records)}
    fam = family(base, toggled, family_id, meta)
    if not isinstance(fam, str):
        for c in fam:
            c["meta"]["n_late"] = len(fam[3]["late_records"])
    return fam


# --- files -------------------------------------------------------------------------------------------

def bounds_of(path, kind):
    ys = [y for c in R.read(path) for y in years_of(c | {"cutoff": c["cutoff"] or c["target"]})]
    return min(ys), max(ys)


def dump(path, families, manifest, dropped):
    cases = [c for fam in families for c in fam]
    body = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    name = f"{path.parent.name}/{path.name}"
    manifest["files"][name] = hashlib.sha256(body.encode()).hexdigest()
    manifest["counts"][name] = {"families": len(families), "cases": len(cases), "dropped": dict(dropped),
                                "placement": dict(Counter(fam[3]["meta"]["placement"] for fam in families))}
    print(name, manifest["counts"][name], manifest["files"][name][:12], flush=True)


def build(real, seed):
    manifest = {"seed": seed, "cap": CAP, "caps": CAPS, "long_sizes": LONG_SIZES, "files": {}, "counts": {}}
    for k in MOVED:
        if not (real / k / "test.jsonl").exists():
            continue
        fams = source_families(real / k / "test.jsonl")
        bounds = bounds_of(real / k / "train.jsonl", k)
        manifest.setdefault("train_years", {})[k] = bounds
        for probe in R.PROBES:
            rng = Random(f"sook-real-probes/{seed}/{k}/{probe}")
            ids = list(fams)
            rng.shuffle(ids)
            built, dropped = [], Counter()
            for fid in ids:
                if len(built) == CAP:
                    break
                fam = moved_family(fams[fid], probe, rng, f"real-{k}-{probe}-{len(built) + 1:05d}", bounds)
                if isinstance(fam, str):
                    dropped[fam] += 1
                else:
                    built.append(fam)
            dump(real / k / f"{probe}.jsonl", built, manifest, dropped)
    for split in ("train", "dev", "test") if (real / "statute" / "test.jsonl").exists() else ():
        fams = source_families(real / "statute" / f"{split}.jsonl")
        rng = Random(f"sook-real-probes/{seed}/role/{split}")
        ids = list(fams)
        rng.shuffle(ids)
        built, dropped = [], Counter()
        for fid in ids:
            if len(built) >= CAPS[split]:
                break
            twins = role_families(fams[fid], rng, f"real-role-{split}-{len(built) // 2 + 1:05d}")
            if isinstance(twins, str):
                dropped[twins] += 1
            else:
                built += twins
        dump(real / "role" / f"{split}.jsonl", built, manifest, dropped)
        by_law = {}
        for fid, cs in fams.items():
            by_law.setdefault(cs["C11"]["law"], []).append(fid)
        rng = Random(f"sook-real-probes/{seed}/long/{split}")
        ids = list(fams)
        rng.shuffle(ids)
        built, dropped = [], Counter()
        for n, fid in enumerate(ids):
            if len(built) >= CAPS[split]:
                break
            size = LONG_SIZES[n % len(LONG_SIZES)]
            seen, others = {fams[fid]["C11"]["article_key"]}, []
            for other in rng.sample(by_law[fams[fid]["C11"]["law"]], len(by_law[fams[fid]["C11"]["law"]])):
                c = fams[other]["C11"]
                if c["article_key"] not in seen and ordered(c["records"], "statute"):
                    seen.add(c["article_key"])
                    others.append(c)
                if len(others) == size - 1:
                    break
            if len(others) < size - 1:
                dropped["law_has_too_few_articles"] += 1
                continue
            fam = long_family(fams[fid], others, size, f"real-long-{split}-{len(built) + 1:05d}")
            if isinstance(fam, str):
                dropped[fam] += 1
            else:
                built.append(fam)
        dump(real / "long" / f"{split}.jsonl", built, manifest, dropped)
    (real / "probes-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return manifest


def probe_files(real):
    out = [(k, real / k / f"{p}.jsonl") for k in MOVED for p in R.PROBES]
    out += [(k, real / k / f"{s}.jsonl") for k in ("role", "long") for s in ("train", "dev", "test")]
    return [(k, p) for k, p in out if p.exists()]


def validate(real):
    """Errors of the built probe files. The gold is checked on a second path: the stated rule over the records that
    are left when the late ones are removed, with no cutoff (what scope-then-answer shows the model)."""
    errors = []
    origin = {k: source_families(real / k / "test.jsonl") for k in MOVED if (real / k / "test.jsonl").exists()}
    for k, path in probe_files(real):
        fams = {}
        for c in R.read(path):
            fams.setdefault(c["family_id"], {})[c["variant"]] = c
            late = set(R.late_records(c))
            if R.text(c) != c["text"]:
                errors.append(f"{c['case_id']}: text is not the rendering of the case")
            if c["late_records"] != sorted(late, key=[r["id"] for r in c["records"]].index):
                errors.append(f"{c['case_id']}: late records do not follow from the dates")
            if solve(c, [r for r in c["records"] if r["id"] not in late], None) != c["gold"]:
                errors.append(f"{c['case_id']}: the case without its late records gives another answer")
            rule = R.scope_rule(c)
            if sorted(R.rule_late(c, R.read_rule(rule, c))) != sorted(late):
                errors.append(f"{c['case_id']}: the scope rule does not give the late records")
            if c["cutoff"] is not None and c["cutoff"] > c["target"]:
                errors.append(f"{c['case_id']}: cutoff after the query time")
        for fid, cs in fams.items():
            if set(cs) != set(R.CELLS):
                errors.append(f"{fid}: cells {sorted(cs)}")
                continue
            g, meta = {v: c["gold"] for v, c in cs.items()}, cs["C11"]["meta"]
            after = meta["placement"] == "after"
            if g["C01"] == g["C00"] or g["C10"] != g["C00"] or g["C11"] != g["C10" if after else "C01"]:
                errors.append(f"{fid}: golds do not fit the placement")
            if bool(cs["C11"]["leak_answer"]) != after:
                errors.append(f"{fid}: leak answer")
            src = origin.get(k, {}).get(meta.get("origin"))
            if meta.get("probe") and src is None:
                errors.append(f"{fid}: no source family")
            elif meta.get("probe") == "cross":
                if after == bool(src["C11"]["late_records"]) or g["C11"] == src["C11"]["gold"]:
                    errors.append(f"{fid}: the family did not change sides")
            elif meta.get("probe"):
                if any(g[v] != src[v]["gold"] or len(cs[v]["late_records"]) != len(src[v]["late_records"]) for v in g):
                    errors.append(f"{fid}: golds or late records differ from the source family")
                if meta["probe"] == "stay" and cs["C11"]["cutoff"] == src["C11"]["cutoff"]:
                    errors.append(f"{fid}: the cutoff did not move")
        if k == "role":
            twins = {}
            for fid, cs in fams.items():
                twins.setdefault(cs["C11"]["meta"]["twin"], {})[cs["C11"]["basis"]] = cs["C11"]
            for t, pair in twins.items():
                if set(pair) != {"promulgated", "effective"} or pair["promulgated"]["gold"] == pair["effective"]["gold"] \
                        or pair["promulgated"]["cutoff"] != pair["effective"]["cutoff"] \
                        or [r["id"] for r in pair["promulgated"]["records"]] != [r["id"] for r in pair["effective"]["records"]]:
                    errors.append(f"{t}: the twins are not one file read two ways")
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--real", type=Path, default=ROOT / "data/processed/real")
    ap.add_argument("--seed", type=int, default=911)
    ap.add_argument("--validate", type=Path, help="check a built folder and exit")
    args = ap.parse_args(argv)
    if not args.validate:
        build(args.real, args.seed)
    errors = validate(args.validate or args.real)
    print("validation:", "\n".join(errors[:20]) or "no errors", f"({len(errors)} errors)" if errors else "")
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()

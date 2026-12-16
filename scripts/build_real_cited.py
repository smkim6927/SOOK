"""SOOK-Real v1: the statute version a court's citation denotes (cited) and the version that governs a case (facts).

  python scripts/build_sook_case.py --families ... --output data/processed/sook_case_ext   # step 1: link citations
  python scripts/build_real_cited.py [--source data/processed/sook_case_ext] [--output data/processed/real]
  python scripts/build_real_cited.py --validate data/processed/real

Real judgments (precedent-kr) x real amendment histories (legalize-kr); nothing is judged by a model. Korean courts
cite a superseded provision with its version, "구 지방세법(2010. 1. 1. 법률 제9924호로 개정되기 전의 것) 제276조": the
article as it stood before amendment No. 9924. Step 1 locates that amendment in the statute's history, so the gold
version is read off the court's own words. The court's phrase is a cutoff written in the wild: versions promulgated
on or after the amendment do not exist for the citation, although the court knew them when it wrote the judgment.

A family is one judgment x one cited article, in the 2x2 of docs/46 (cells C00, C01, C10, C11):
  constraint  cited: the court's marked citation (C1x) or the bare article name (C0x: the latest version recorded)
              facts: the judgment's disposition and the opening of its reasons, every version note removed
                     (C1x), or nothing (C0x: the latest version recorded)
  record      "after" families toggle the versions after the gold one, known to the court but excluded (C11 is
              the leak cell); "before" families toggle the gold version itself, which the constraint does not exclude
Records are the article's versions with different text that were in force by the judgment date: at most 3 before the
gold one, the gold one, and (after families) every later one. Each record shows 300 characters of the article, placed
where that version differs from the one before it. The same families feed both tasks; `facts` keeps a family only when
its excerpt holds a date inside the gold version's window, and labels how the other dates sit (meta.facts_tier).

Splits are by statute: the 20 SOOK-KR statutes keep their split, every other statute is assigned by a hash of its
name. A judgment that cites statutes of two splits stays in the later one only (test > dev > train).
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from sook.lm import real as R  # noqa: E402
import build_sook_case as B  # noqa: E402
import sook_case as SC  # noqa: E402

CONTEXT, MAX_LATE, TRIM, FACTS = 3, 5, 300, 1500
CAPS = {"train": 2000, "dev": 400, "test": 1500}
SOOK_KR = {"dev": ["국가재정법", "민원처리에관한법률", "지방재정법"],
           "test": ["보조금관리에관한법률", "지방자치단체를당사자로하는계약에관한법률", "지방자치법", "행정기본법"],
           "train": ["공공기관의정보공개에관한법률", "공유재산및물품관리법", "국가를당사자로하는계약에관한법률", "지방공기업법",
                     "지방교부세법", "지방세기본법", "지방세징수법", "지방자치단체보조금관리에관한법률", "지방회계법",
                     "행정규제기본법", "행정심판법", "행정절차법", "행정조사기본법"]}
ISO = re.compile(r"\d{4}-\d{2}-\d{2}$")
NAMES_VERSION = re.compile(r"되기\s*전의?\s*것|개정된\s*것|제\s*\d+\s*호로")
CUE = re.compile(r"구법|구\s법|신법|개정\s*전|개정\s*후|개정되|개정된|개정으로|종전\s*(?:의\s*)?(?:규정|법)"
                 r"|(?<![가-힣])구\s?[「‘'\"]?[가-힣·ㆍ ]{1,40}?(?:법률|법|령|규칙)|이하\s*같다\s*\)")
# a whole version note with what follows it inside the parentheses ("…개정되기 전의 것, 이하 '구 상표법'이라 한다)")
NOTE = re.compile(r"\([^()]{0,200}?되기\s*전의\s*것[^()]{0,120}?\)")
OLD_NAME = re.compile(r"(?<![가-힣])구\s+(?=[「‘'\"]?[가-힣][가-힣·ㆍ ]{0,40}?(?:법률|법|령|규칙))")


def split_of(law, salt="sook-real-v1"):
    for split, laws in SOOK_KR.items():
        if law in laws:
            return split
    h = int(hashlib.sha256(f"{salt}/{law}".encode()).hexdigest(), 16) % 10
    return "test" if h < 2 else "dev" if h == 2 else "train"


def squash(text):
    return re.sub(r"\s+", "", text or "")


def shown(texts):
    """TRIM characters of each version, placed where it differs from the version before it (the first: from the
    one after), as an amendment table shows the amended part; an ellipsis marks each cut end."""
    texts = [" ".join((t or "").split()) for t in texts]
    out = []
    for k, t in enumerate(texts):
        other = texts[k - 1] if k else texts[min(1, len(texts) - 1)]
        p = next((i for i, (a, b) in enumerate(zip(t, other)) if a != b), min(len(t), len(other)))
        start = min(max(0, p - TRIM // 3), max(0, len(t) - TRIM))
        out.append(("…" if start else "") + t[start:start + TRIM].strip() + ("…" if start + TRIM < len(t) else ""))
    return out


def runs(versions):
    """The article's versions with consecutive identical texts merged (a law-level amendment that left the article
    as it was is not a version of the article); None if the history is not in promulgation order."""
    out = []
    for v in versions:
        if not ISO.match(v["promulgated"] or "") or (out and v["promulgated"] < out[-1]["last"]):
            return None
        key = (v["status"], squash(v["text"]))
        if out and out[-1]["key"] == key:
            out[-1]["members"].append(v["id"])
            out[-1]["last"] = v["promulgated"]
            continue
        out.append({"key": key, "id": v["id"], "promulgated": v["promulgated"], "last": v["promulgated"],
                    "effective": v["lo"], "status": v["status"], "text": v["text"], "members": [v["id"]]})
    return out


def article_display(row):
    m = B.CITE.search(row["citation"])
    if not m or not m.group("art"):
        return SC.article_name(row)
    name = " ".join(m.group("name").split())
    return f"{name} 제{m.group('art')}조" + (f"의{m.group('br')}" if m.group("br") else "")


def layout(row, versions):
    """The family's records, gold and toggled records, or the reason (a string) it is left out."""
    day = row["date"]
    if not day or not ISO.match(day):
        return "no_judgment_date"
    rs = runs(versions)
    if rs is None:
        return "history_out_of_order"
    g = next((i for i, r in enumerate(rs) if row["applied"] in r["members"]), None)
    if g is None:
        return "applied_version_missing"
    cut = row["amendment_promulgated"]
    if rs[g]["promulgated"] >= cut:
        return "applied_not_before_amendment"
    dated = lambda i: bool(ISO.match(rs[i]["effective"] or ""))  # noqa: E731
    late = [i for i, r in enumerate(rs) if i > g and r["promulgated"] <= day]
    while late and dated(late[-1]) and rs[late[-1]]["effective"] > day:
        late.pop()  # promulgated but not yet in force on the judgment date: the court could not apply it
    if any(rs[i]["promulgated"] < cut for i in late):
        return "later_version_before_amendment"
    if sum(rs[i]["promulgated"] == cut for i in late) > 1:
        return "two_versions_on_amendment_day"
    can_after, can_before = 1 <= len(late) <= MAX_LATE, g >= 1
    if not (can_after or can_before):
        return "too_many_later_versions" if len(late) > MAX_LATE else "single_version"
    after = can_after and (not can_before or int(row["id"], 16) % 2 == 0)
    idx = list(range(max(0, g - CONTEXT), g + 1)) + (late if after else [])
    if any(rs[i]["status"] != "in_force" for i in idx):
        return "shown_version_not_in_force"
    if not all(dated(i) for i in idx):
        return "effective_date_unknown"
    if any(rs[i]["effective"] > day for i in idx) or any(rs[b]["effective"] < rs[a]["effective"] for a, b in zip(idx, idx[1:])):
        return "effect_out_of_order"
    texts = shown([rs[i]["text"] for i in idx])
    records = [{"id": f"v{n}", "version_id": rs[i]["id"], "promulgated": rs[i]["promulgated"],
                "effective": rs[i]["effective"], "text": t} for n, (i, t) in enumerate(zip(idx, texts, strict=True), 1)]
    at = {i: r["id"] for i, r in zip(idx, records, strict=True)}
    until = rs[g + 1]["effective"] if g + 1 < len(rs) and ISO.match(rs[g + 1]["effective"] or "") else None
    return {"records": records, "after": after, "gold": at[g], "prev": at.get(g - 1), "last": records[-1]["id"],
            "toggled": [at[i] for i in late] if after else [at[g]], "window": (rs[g]["effective"], until),
            "amendment_shown": after and rs[late[0]]["promulgated"] == cut,
            "differs": all(a["text"] != b["text"] for a, b in zip(records, records[1:]))}


START = re.compile(r"【\s*주\s*문\s*】|【\s*이\s*유\s*】")  # the disposition, else the reasons ("【이 유】" also occurs)


def excerpt(text):
    """The disposition and the opening of the reasons (headnotes left out), version notes removed, on one line."""
    m = START.search(text)
    i = m.start() if m else max(0, text.find("## 판례내용"))
    body = " ".join(OLD_NAME.sub("", SC.mask(NOTE.sub("", text[i:]))).split())
    cut = body[:FACTS]
    j = cut.rfind("다. ")
    cut = (cut[:j + 2] if j > FACTS // 2 else cut).strip()
    return cut


def tier(cut, window):
    """How the dates of the excerpt sit against the gold version's window in force: all inside, the earliest
    inside, some inside, or none (the family is then left out of `facts`)."""
    lo, hi = window
    dates = sorted(SC.dates_in(cut))
    inside = [d for d in dates if lo <= d and (hi is None or d < hi)]
    if not inside:
        return "none", dates
    return ("all" if len(inside) == len(dates) else "earliest" if dates[0] in inside else "some"), dates


def cases(fam, task, family_id):
    lay, row = fam["layout"], fam["row"]
    keep = [r for r in lay["records"] if r["id"] not in lay["toggled"]]
    gold = {"C00": lay["gold"], "C01": lay["last"], "C10": lay["gold"], "C11": lay["gold"]} if lay["after"] else \
           {"C00": lay["prev"], "C01": lay["gold"], "C10": lay["prev"], "C11": lay["gold"]}
    out = []
    for cell in R.CELLS:
        full, anchored = cell[2] == "1", cell[1] == "1"
        records = lay["records"] if full else keep
        late = lay["toggled"] if lay["after"] and full and anchored else []
        c = {"case_id": f"{family_id}-{cell}", "family_id": family_id, "variant": cell, "task": task,
             "article": fam["article"], "court": row["court"] or "법원", "judged": row["date"],
             "citation": " ".join(row["citation"].split()), "cutoff": row["amendment_promulgated"] if anchored else None,
             "after_cutoff": lay["after"], "records": records, "late_records": late, "gold": gold[cell],
             "gold_version_id": next(r["version_id"] for r in records if r["id"] == gold[cell]),
             "leak_answer": lay["last"] if late else None, "meta": dict(fam["meta"])}
        if task == "facts":
            c["facts"] = fam["facts"]
        c["text"] = R.text(c)
        c["answer"] = json.dumps({"versions": {R.FIELD: gold[cell]}, "decisions": {}})
        out.append(c)
    return out


def families(rows, timelines, precedents):
    """Families that pass every check, the reasons the others were dropped, and the same for the facts task."""
    out, dropped, facts_dropped = [], Counter(), Counter()
    texts = {}
    for row in rows:
        lay = layout(row, timelines[row["article_key"]])
        if isinstance(lay, str):
            dropped[lay] += 1
            continue
        fam = {"row": row, "layout": lay, "article": article_display(row), "law": row["family"],
               "meta": {"law": row["family"], "law_kind": row["kind"], "placement": "after" if lay["after"] else "before",
                        "n_records": len(lay["records"]), "n_late": len(lay["toggled"]) if lay["after"] else 0,
                        "amendment_shown": bool(lay["amendment_shown"]), "year": int(row["date"][:4]),
                        "court_level": "대법원" if row["judgment"].split("/")[1] == "대법원" else "하급심",
                        "shown_text_differs": lay["differs"]}}
        path = row["judgment"]
        if path not in texts:
            raw = (precedents / path).read_text(encoding="utf-8", errors="replace")
            texts[path] = excerpt(raw.split("\n---", 2)[-1] if raw.startswith("---") else raw)
        cut = texts[path]
        if NAMES_VERSION.search(cut):
            facts_dropped["excerpt_names_a_version"] += 1
        elif CUE.search(cut):  # "구법", "개정 전", a leftover "구 ○○법" or the tail of a removed note
            facts_dropped["excerpt_says_old_or_new_law"] += 1
        else:
            t, dates = tier(cut, lay["window"])
            if t == "none":
                facts_dropped["no_date_in_gold_window"] += 1
            else:
                fam["facts"], fam["facts_meta"] = cut, {"facts_tier": t, "facts_dates": len(dates)}
        out.append(fam)
    return out, dropped, facts_dropped


def assign(fams):
    """{split: families}; a judgment stays only in the latest split it reaches."""
    by = {"train": [], "dev": [], "test": []}
    for f in fams:
        by[split_of(f["law"])].append(f)
    taken = set()
    for split in ("test", "dev", "train"):
        by[split] = [f for f in by[split] if f["row"]["judgment"] not in taken]
        taken |= {f["row"]["judgment"] for f in by[split]}
    return by


def rule(case):
    """The answer of the stated rule for a cited case: the latest record, or with a marked citation the latest one
    promulgated before the amendment it names (must reproduce every gold)."""
    usable = [r for r in case["records"] if case["cutoff"] is None or r["promulgated"] < case["cutoff"]]
    return usable[-1]["id"] if usable else None


def date_rule(case, pick):
    """Facts baseline: the record in force on the earliest or latest date of the excerpt."""
    dates = sorted(SC.dates_in(case.get("facts", ""))) if case["cutoff"] is not None else []
    if not dates:
        return case["records"][-1]["id"]
    day = dates[0] if pick == "earliest" else dates[-1]
    usable = [r for r in case["records"] if r["effective"] <= day]
    return (usable or case["records"][:1])[-1]["id"]


def baselines(rows):
    """Accuracy of fixed rules per cell (how far a shortcut goes)."""
    out = {}
    names = {"last_record": lambda c: c["records"][-1]["id"], "first_record": lambda c: c["records"][0]["id"],
             "second_to_last_if_constrained": lambda c: c["records"][-2 if c["cutoff"] and len(c["records"]) > 1 else -1]["id"]}
    if rows and rows[0]["task"] == "facts":
        names |= {"in_force_on_earliest_date": lambda c: date_rule(c, "earliest"),
                  "in_force_on_latest_date": lambda c: date_rule(c, "latest")}
    for name, f in names.items():
        hit = Counter()
        n = Counter()
        for c in rows:
            key = c["variant"] + ("" if c["variant"] != "C11" else "_after" if c["after_cutoff"] else "_before")
            n[key] += 1
            hit[key] += f(c) == c["gold"]
        out[name] = {k: round(hit[k] / n[k], 4) for k in sorted(n)}
    return out


def validate(folder):
    """Errors of the written files (an empty list when every check holds)."""
    errors = []
    for task in ("cited", "facts"):
        for split in ("train", "dev", "test"):
            rows = R.read(folder / task / f"{split}.jsonl")
            fams = {}
            for c in rows:
                fams.setdefault(c["family_id"], {})[c["variant"]] = c
                ids = [r["id"] for r in c["records"]]
                if R.text(c) != c["text"]:
                    errors.append(f"{c['case_id']}: text is not the rendering of the case")
                if c["gold"] not in ids or (c["leak_answer"] is not None and c["leak_answer"] not in ids):
                    errors.append(f"{c['case_id']}: gold or leak answer is not a record")
                if task == "cited" and rule(c) != c["gold"]:
                    errors.append(f"{c['case_id']}: the stated rule gives {rule(c)}, gold {c['gold']}")
                if c["cutoff"] is not None:
                    late = [r["id"] for r in c["records"] if r["promulgated"] >= c["cutoff"]]
                    if late != c["late_records"]:
                        errors.append(f"{c['case_id']}: late records {c['late_records']} but dates give {late}")
                elif c["late_records"]:
                    errors.append(f"{c['case_id']}: late records without a constraint")
                if task == "facts" and c["cutoff"] is not None and (NAMES_VERSION.search(c["facts"]) or CUE.search(c["facts"])):
                    errors.append(f"{c['case_id']}: the excerpt names a version")
                if any(a["promulgated"] > b["promulgated"] or a["effective"] > b["effective"]
                       for a, b in zip(c["records"], c["records"][1:])):
                    errors.append(f"{c['case_id']}: records out of order")
            for fid, cells in fams.items():
                if set(cells) != set(R.CELLS):
                    errors.append(f"{fid}: cells {sorted(cells)}")
                    continue
                after = cells["C11"]["after_cutoff"]
                if after and not (cells["C10"]["gold"] == cells["C11"]["gold"] == cells["C00"]["gold"] != cells["C01"]["gold"]
                                  and cells["C11"]["leak_answer"] == cells["C01"]["gold"]):
                    errors.append(f"{fid}: after-family golds")
                if not after and not (cells["C10"]["gold"] == cells["C00"]["gold"] != cells["C11"]["gold"] == cells["C01"]["gold"]):
                    errors.append(f"{fid}: before-family golds")
                if cells["C10"]["records"] != cells["C00"]["records"] or cells["C11"]["records"] != cells["C01"]["records"]:
                    errors.append(f"{fid}: the constraint changed the records")
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, default=ROOT / "data/processed/sook_case_ext")
    ap.add_argument("--precedents", type=Path, default=ROOT / "external/repos/precedent-kr")
    ap.add_argument("--output", type=Path, default=ROOT / "data/processed/real")
    ap.add_argument("--seed", type=int, default=911)
    ap.add_argument("--validate", type=Path, help="check a built folder and exit")
    args = ap.parse_args(argv)
    if args.validate:
        errors = validate(args.validate)
        print("\n".join(errors[:20]) or "no errors")
        raise SystemExit(bool(errors))
    rows = R.read(args.source / "candidates.jsonl")
    timelines = {r["article_key"]: r["versions"] for r in R.read(args.source / "timelines.jsonl")}
    fams, dropped, facts_dropped = families(rows, timelines, args.precedents)
    by = assign(fams)
    source = json.loads((args.source / "manifest.json").read_text(encoding="utf-8"))
    for task in ("cited", "facts"):
        folder = args.output / task
        folder.mkdir(parents=True, exist_ok=True)
        manifest = {"task": task, "precedents": source["precedents"], "statutes": source["statutes"],
                    "candidates": len(rows), "dropped": dict(dropped.most_common()),
                    "settings": {"context": CONTEXT, "max_late": MAX_LATE, "trim": TRIM, "facts_chars": FACTS,
                                 "caps": CAPS, "seed": args.seed},
                    "splits": {}, "files": {}}
        if task == "facts":
            manifest["facts_dropped"] = dict(facts_dropped.most_common())
        index = []
        for split in ("train", "dev", "test"):
            pool = [f for f in by[split] if task == "cited" or "facts" in f]
            pool.sort(key=lambda f: f["row"]["id"])
            picked = Random(f"sook-real-v1/{args.seed}/{task}/{split}").sample(pool, min(CAPS[split], len(pool)))
            picked.sort(key=lambda f: (f["row"]["date"], f["row"]["id"]))
            out = []
            for n, fam in enumerate(picked, 1):
                fid = f"real-{task}-{split}-{n:05d}"
                if task == "facts":
                    fam = {**fam, "meta": {**fam["meta"], **fam["facts_meta"]}}
                out += cases(fam, task, fid)
                index.append({"family_id": fid, "candidate": fam["row"]["id"], "judgment": fam["row"]["judgment"],
                              "source": fam["row"]["source"], "article_key": fam["row"]["article_key"],
                              "applied": fam["row"]["applied"], "amendment": fam["row"]["amendment"]})
            body = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in out)
            (folder / f"{split}.jsonl").write_text(body, encoding="utf-8")
            manifest["files"][f"{split}.jsonl"] = hashlib.sha256(body.encode()).hexdigest()
            meta = [c["meta"] for c in out if c["variant"] == "C11"]
            manifest["splits"][split] = {
                "eligible_families": len(pool), "families": len(picked), "cases": len(out),
                "laws": dict(Counter(m["law"] for m in meta).most_common()),
                "placement": dict(Counter(m["placement"] for m in meta)),
                "n_late": dict(sorted(Counter(m["n_late"] for m in meta if m["placement"] == "after").items())),
                "amendment_shown": sum(m["amendment_shown"] for m in meta),
                "court_level": dict(Counter(m["court_level"] for m in meta)),
                "decade": dict(sorted(Counter(f"{m['year'] // 10 * 10}s" for m in meta).items())),
                "shown_text_identical": sum(not m["shown_text_differs"] for m in meta),
                **({"facts_tier": dict(Counter(m["facts_tier"] for m in meta))} if task == "facts" else {}),
                "rule_baselines": baselines(out)}
        (folder / "family_index.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in index),
                                                   encoding="utf-8")
        (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(task, {s: (v["families"], v["cases"]) for s, v in manifest["splits"].items()}, flush=True)
    errors = validate(args.output)
    print("validation:", "\n".join(errors[:20]) or "no errors")
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()

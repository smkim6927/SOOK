"""SOOK-Case, step 1: real Korean judgments that name the statute version they applied (CPU).

  git clone --depth 1 https://github.com/legalize-kr/precedent-kr external/repos/precedent-kr
  python scripts/build_sook_case.py [--families ...] [--output data/processed/sook_case]

Korean courts cite a superseded provision with its exact version, e.g. "구 지방세법(2010. 3. 31. 법률
제10221호로 전부개정되기 전의 것) 제111조": the text as it stood before amendment No. 10221. The
amendment's promulgation number locates it in the statute's real amendment history (legalize-kr, the
same source and parser as SOOK-KR), and the applied article version is the last version of that
article before the amendment. Nothing here is judged by a model: the gold version is read off the
court's own citation and checked against the history (the cited promulgation date must match).

Writes candidates.jsonl (one row per judgment x cited article, with the applied version, its window
in force, whether the amendment changed the article, the version in force on the judgment date, and
the passage around the citation), timelines.jsonl (every version of the cited articles: promulgation,
effective window, text) and manifest.json (sources, counts).
Rows that fail a check are counted by reason, never kept.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmarks.kr_law import corpus as kc  # noqa: E402
from build_kr_law import DEFAULT_FAMILIES  # noqa: E402

# the 20 SOOK-KR statutes and the statutes courts cite most often with a version (count of 12/14)
FAMILIES = DEFAULT_FAMILIES + ["지방세법", "소득세법", "법인세법", "국세기본법", "산업재해보상보험법", "상속세및증여세법",
                               "지방세특례제한법", "조세특례제한법", "부가가치세법", "도시및주거환경정비법"]
CITE = re.compile(
    r"구\s*「?\s*(?P<name>[가-힣A-Za-z0-9·ㆍ ]{2,60}?(?:법률|법|령|규칙))\s*」?\s*"
    r"\(\s*(?P<y>\d{4})\s*\.\s*(?P<m>\d{1,2})\s*\.\s*(?P<d>\d{1,2})\s*\.\s*"
    r"(?P<kind>법률|대통령령|[가-힣]{1,12}령)\s*제\s*(?P<no>\d+)\s*호로?\s*(?:일부\s*|전부\s*)?"
    r"(?:개정|폐지)되기\s*전의\s*것[^)\n]{0,30}\)\s*(?:제\s*(?P<art>\d+)\s*조(?:\s*의\s*(?P<br>\d+))?)?")
KIND = {"법률": "법률", "대통령령": "시행령"}  # any other 령 (부령) is a 시행규칙


def compact(name):
    return re.sub(r"[\s·ㆍ]", "", name)


def family_kind(name):
    name = compact(name)
    for suffix in ("시행령", "시행규칙"):
        if name.endswith(suffix):
            return name[:-len(suffix)], suffix
    return name, "법률"


def meta(text):
    head = text.split("\n---", 1)[0]
    get = lambda k: (re.search(rf"^{k}:\s*'?([^'\n]*)'?", head, re.M) or [None, None])[1]  # noqa: E731
    return {"case_no": get("사건번호"), "court": get("법원명"), "date": get("선고일자"), "kind": get("사건종류"),
            "serial": get("판례일련번호"), "source": get("출처")}


def scan(root, families):
    """(path, meta, match) for every citation of a superseded version in the precedent clone."""
    out = []
    for path in sorted(root.rglob("*.md")):
        if path.name == "README.md" or ".git" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if "전의 것" not in text and "전의것" not in text:
            continue
        info = None
        for m in CITE.finditer(text):
            fam, kind = family_kind(m.group("name"))
            if fam in families:
                info = info or meta(text)
                out.append((path.relative_to(root).as_posix(), info, m, text))
    return out


def link(cites, corpus):
    """Candidate rows and the count of each reason a citation was dropped."""
    fvs = {}
    order = {}
    for fv in corpus.file_versions:
        order.setdefault((fv.family, fv.kind), []).append(fv)
    for key, versions in order.items():
        for i, fv in enumerate(versions):
            fvs[(fv.family, fv.kind, int(fv.promulgation_no))] = (i, fv)
    index = {fv.version_id: i for versions in order.values() for i, fv in enumerate(versions)}
    rows, dropped, seen = [], Counter(), set()
    for path, info, m, text in cites:
        fam, kind = family_kind(m.group("name"))
        cited_kind = KIND.get(m.group("kind"), "시행규칙")
        if cited_kind != kind:
            dropped["kind_mismatch"] += 1
            continue
        hit = fvs.get((fam, kind, int(m.group("no"))))
        if hit is None:
            dropped["amendment_not_in_history"] += 1
            continue
        n, amendment = hit
        cited_day = f"{int(m.group('y')):04d}-{int(m.group('m')):02d}-{int(m.group('d')):02d}"
        if str(amendment.promulgated) != cited_day:
            dropped["promulgation_date_mismatch"] += 1
            continue
        if info["date"] and cited_day > info["date"]:  # a court cannot cite a later amendment: bad metadata or link
            dropped["amendment_after_judgment"] += 1
            continue
        if not m.group("art"):
            dropped["no_article_cited"] += 1
            continue
        number = kc.article_number(m.group("art"), m.group("br"))
        key = f"{fam}/{kind}:{number}"
        timeline = corpus.timelines.get(key)
        if not timeline:
            dropped["article_not_in_history"] += 1
            continue
        before = [v for v in timeline if index[v.file_version] < n]
        if not before or before[-1].status != "in_force":
            dropped["no_version_in_force_before"] += 1
            continue
        applied = before[-1]
        if (path, key) in seen:
            dropped["duplicate_in_judgment"] += 1
            continue
        seen.add((path, key))
        later = [v for v in timeline if index[v.file_version] > index[applied.file_version]]
        changed = any(v.file_version == amendment.version_id for v in later)
        until = later[0].lo if later else None
        status, version = kc.governing_version(timeline, kc.parse_day(info["date"])) if info["date"] else ("unknown", None)
        on_judgment = version.version_id if version is not None else status
        start = max(0, m.start() - 600)
        rows.append({
            "id": hashlib.sha256(f"{path}|{key}".encode()).hexdigest()[:16], "judgment": path, **info,
            "citation": m.group(0).strip(), "article_key": key, "family": fam, "kind": kind,
            "amendment": amendment.version_id, "amendment_no": int(m.group("no")),
            "amendment_promulgated": str(amendment.promulgated), "amendment_effective": str(amendment.effective),
            "applied": applied.version_id, "applied_from": str(applied.lo), "applied_from_hi": str(applied.hi),
            "applied_until": str(until) if until else None, "versions": len(timeline),
            "amendment_changed_article": changed, "on_judgment_date": on_judgment,
            "differs_from_judgment_date": on_judgment != applied.version_id,
            "passage": text[start:m.end() + 600],
        })
    return rows, dropped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--precedents", type=Path, default=ROOT / "external/repos/precedent-kr")
    ap.add_argument("--statutes", type=Path, default=ROOT / "external/repos/legalize-kr")
    ap.add_argument("--families", nargs="+", default=FAMILIES)
    ap.add_argument("--output", type=Path, default=ROOT / "data/processed/sook_case")
    ap.add_argument("--chunk", type=int, default=0,
                    help="statutes per corpus build (0: all at once). Many statutes at once need more memory than "
                         "8 GB; the rows are the same, in statute order instead of judgment order")
    args = ap.parse_args(argv)
    rev = lambda repo: subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,  # noqa: E731
                                      check=True).stdout.strip()
    cites = scan(args.precedents, set(args.families))
    print(f"citations of superseded versions in {len({c[0] for c in cites})} judgments: {len(cites)}", flush=True)
    versions_of = lambda corpus, key: [  # noqa: E731
        {"id": v.version_id, "promulgated": str(v.promulgated), "lo": str(v.lo), "hi": str(v.hi) if v.hi else None,
         "status": v.status, "change_type": v.change_type, "basis": v.basis, "text": v.text} for v in corpus.timelines[key]]
    rows, dropped, timelines = [], Counter(), {}
    if args.chunk:
        histories = kc.file_histories(args.statutes, [f"kr/{f}/" for f in args.families])
        for k in range(0, len(args.families), args.chunk):
            part = set(args.families[k:k + args.chunk])
            corpus = kc.build_corpus(args.statutes, sorted(part),
                                     histories={p: h for p, h in histories.items() if p.split("/")[1] in part})
            got, drop = link([c for c in cites if family_kind(c[2].group("name"))[0] in part], corpus)
            rows += got
            dropped.update(drop)
            timelines.update({key: versions_of(corpus, key) for key in {r["article_key"] for r in got}})
            print(f"statutes {k + len(part)}/{len(args.families)}: {len(rows)} candidates", flush=True)
            del corpus
    else:
        corpus = kc.build_corpus(args.statutes, args.families)
        rows, dropped = link(cites, corpus)
        timelines = {key: versions_of(corpus, key) for key in {r["article_key"] for r in rows}}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "candidates.jsonl").open("w", encoding="utf-8") as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (args.output / "timelines.jsonl").open("w", encoding="utf-8") as out:  # the cited articles' histories
        for key in sorted(timelines):
            out.write(json.dumps({"article_key": key, "versions": timelines[key]}, ensure_ascii=False) + "\n")
    counts = {
        "citations": len(cites), "judgments_citing": len({c[0] for c in cites}), "dropped": dict(dropped),
        "candidates": len(rows), "judgments": len({r["judgment"] for r in rows}),
        "amendment_changed_article": sum(r["amendment_changed_article"] for r in rows),
        "differs_from_judgment_date": sum(r["differs_from_judgment_date"] for r in rows),
        "both": sum(r["amendment_changed_article"] and r["differs_from_judgment_date"] for r in rows),
        "by_family": dict(Counter(r["family"] for r in rows).most_common()),
        "by_case_type": dict(Counter(r["kind"] for r in rows).most_common()),
        "by_decision_year": dict(sorted(Counter((r["date"] or "")[:4] for r in rows).items())),
        "versions_per_article": dict(sorted(Counter(min(r["versions"], 10) for r in rows).items())),
    }
    manifest = {"precedents": {"url": "https://github.com/legalize-kr/precedent-kr", "revision": rev(args.precedents),
                               "license": "판례 원문: 공공저작물; repository structure and metadata: MIT (README)"},
                "statutes": {"url": "https://github.com/legalize-kr/legalize-kr", "revision": rev(args.statutes)},
                "families": args.families, "counts": counts}
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

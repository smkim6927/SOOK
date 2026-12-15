"""Build SOOK-Real/appeal: a 2x2 "cutoff x late record" dataset from real Korean Supreme Court judgments.

A family is one Supreme Court judgment with exactly one dated lower-court ruling (원심판결).
R1 = the lower ruling, R2 = the Supreme Court ruling with its real 주문.  Question: does the lower
ruling stand as of the query?  Cells (the late record is R2, cutoff K = midpoint of the two dates):

  C00  no cutoff, R2 removed  -> stands
  C01  no cutoff, R2 present  -> set_aside (reversed) / stands (affirmed)
  C10  cutoff K,  R2 removed  -> stands
  C11  cutoff K,  R2 present  -> stands (using R2 is a leak)

Example:
  python scripts/build_real_appeal.py --repo external/repos/precedent-kr \
      --output data/processed/real/appeal
  python scripts/build_real_appeal.py --validate data/processed/real/appeal
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = ROOT / "external" / "repos" / "precedent-kr"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "real" / "appeal"
SOURCE_URL = "https://github.com/legalize-kr/precedent-kr"
CELLS = ("C00", "C01", "C10", "C11")
CAPS = {"train": 6000, "dev": 800, "test": None}
MAX_JUMUN = 300
MAX_GAP_DAYS = 3650
QUERY = "질의 시점 기준으로 원심판결(R1)은 유지되는가?"

# ---------------------------------------------------------------- parsing

_WS = re.compile(r"[\s　 ]+")
_TAG = re.compile(r"【([^】\n]{1,40})】")
_DATE = re.compile(r"(\d{4})\s*\.\s*(\d{1,2})\s*\.\s*(\d{1,2})\s*\.?")
_CASE_TOKEN = re.compile(r"\d{2,4}\s?[가-힣]{1,4}\s?\d+")
_TWO_TIER = re.compile(r"^제 ?1 ?심\s*[가-힣 ]+?,\s*제 ?2 ?심\s*(?=[가-힣])")
_LOWER = re.compile(
    r"^(?P<court>[가-힣][가-힣 ()·]*?)\s*"
    r"(?P<y>\d{4})\s*\.\s*(?P<m>\d{1,2})\s*\.\s*(?P<d>\d{1,2})\s*\.?\s*"
    r"선고\s*(?P<case>[0-9가-힣(),·\- ]+?)\s*판결\.?$"
)


def norm_ws(text):
    return _WS.sub(" ", text).strip()


def kdate(d):
    """2025-06-13 -> '2025. 6. 13.' (the form used inside judgments)."""
    return f"{d.year}. {d.month}. {d.day}."


def parse_front_matter(text):
    """Return (meta dict, body).  Minimal YAML: flat `key: value` lines only."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    meta = {}
    for line in text[3:end].splitlines():
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = value.strip().strip("'\"")
    return meta, text[end + 4:]


def tagged_sections(body):
    """List of (tag without spaces, text up to the next tag) inside ## 판례내용."""
    start = body.find("## 판례내용")
    if start >= 0:
        body = body[start:]
    out = []
    marks = list(_TAG.finditer(body))
    for i, m in enumerate(marks):
        stop = marks[i + 1].start() if i + 1 < len(marks) else len(body)
        out.append((_WS.sub("", m.group(1)), body[m.end():stop]))
    return out


def parse_lower_line(raw):
    """Parse the text after 【원심판결】.

    Returns ({court, date, case_no}, None) for exactly one dated ruling, else (None, reason).
    """
    s = norm_ws(raw)
    if not s:
        return None, "lower_line_empty"
    # Old style "제1심 서울지방, 제2심 서울고등 1962. 2. 9. 선고 61민공303 판결": the only dated
    # ruling is the second-instance one, which is the judgment under appeal.
    s = _TWO_TIER.sub("", s)
    n_dates = len(_DATE.findall(s))
    if n_dates == 0:
        return None, "lower_no_date"
    if n_dates > 1 or s.count("선고") > 1 or "제1심" in s or "제2심" in s or "환송" in s:
        return None, "lower_multiple"
    m = _LOWER.match(s)
    if not m or not _CASE_TOKEN.search(m.group("case")):
        return None, "lower_unparsed"
    try:
        d = date(int(m.group("y")), int(m.group("m")), int(m.group("d")))
    except ValueError:
        return None, "lower_bad_date"
    return {"court": norm_ws(m.group("court")), "date": d, "case_no": norm_ws(m.group("case"))}, None


# ---------------------------------------------------------------- 주문 classification

_SENT = re.compile(r"(?<=다)\s*\.\s*|(?<=한다)\s+")
_ENUM = re.compile(r"^(?:\d+\s*\.|[가-하]\s*\.)\s*")
_REV_HEAD = re.compile(
    r"^(?:피고인에 대한 )?원(?:심)?\s?(?:판결)?(?:을|(?:과| 및|,) ?제 ?1 ?심 ?판결을)\s?(?:모두 |각 |전부 )?파기(?:하고|한다|하여)"
)
_DISMISS = re.compile(r"상고(?:를|는)?\s?(?:모두 |각 |각각 |전부 )?기각한다$")
_ANCILLARY = re.compile(r"(비용.*부담|구금일수.*산입)")
_BLOCK_AFFIRM = ("파기", "각하", "나머지", "부분", "취소", "변경", "경정", "환송", "이송", "항고", "종료", "취하")


def norm_jumun(jumun):
    """Whitespace-normalised 주문 with spaced verb forms joined (classification only)."""
    s = norm_ws(jumun)
    return re.sub(r"(기각|파기|각하|환송|이송) (한다|하고|하여)", r"\1\2", s)


def split_sentences(jumun):
    parts = [_ENUM.sub("", s.strip()) for s in _SENT.split(norm_jumun(jumun))]
    return [s for s in parts if s.strip(" .")]


def classify_jumun(jumun):
    """Return (outcome_class, reason).  outcome_class in {reversed, affirmed, other}.

    Conservative: `reversed` only when the 주문 opens by setting the whole lower judgment aside and
    nothing is dismissed; `affirmed` only when every sentence is an appeal dismissal or an ancillary
    cost / detention-credit clause.
    """
    s = _ENUM.sub("", norm_jumun(jumun))
    if not s:
        return "other", "jumun_empty"
    sents = split_sentences(s)
    if "경정" in s:
        return "other", "correction"
    if "파기" in s:
        if not _REV_HEAD.match(s):
            if re.search(r"원(?:심)?\s?판결\s?중|부분", s):
                return "other", "partial_reversal"
            return "other", "unclear"
        # an appeal that is also dismissed somewhere (other party, 부대상고, 나머지 상고) -> not whole
        if re.search(r"상고[^.]*?(기각|각하)", s):
            return "other", "mixed"
        return "reversed", "whole_reversal"
    if "각하" in s:
        return "other", "dismissed_inadmissible"
    if "상고" in s and "기각" in s:
        core = 0
        for sent in sents:
            body = sent.rstrip(". ")
            if _ANCILLARY.search(body) and "기각" not in body:
                continue
            if _DISMISS.search(body) and not any(tok in body for tok in _BLOCK_AFFIRM):
                core += 1
                continue
            return "other", "nonstandard_dismissal"
        return ("affirmed", "appeal_dismissed") if core else ("other", "unclear")
    return "other", "unclear"


# ---------------------------------------------------------------- family extraction

_REMAND = re.compile(r"환송 ?(?:전|후)(?:의)? ?(?:원심|당심|판결)|환송판결|파기환송")


def clean_case_name(name):
    """Drop bracketed editorial notes: [..], 〈..〉, <..> and a trailing '(... 사건)'."""
    s = re.sub(r"\[[^\]]*\]|〈[^〉]*〉|<[^>]*>", "", name or "")
    s = re.sub(r"\([^()]*사건\)\s*$", "", s)
    return norm_ws(s)


def extract_family(text, field):
    """Return (family dict, None) or (None, exclusion reason)."""
    meta, body = parse_front_matter(text)
    if meta.get("법원명") != "대법원":
        return None, "not_supreme_court"
    try:
        sdate = date.fromisoformat(meta.get("선고일자", ""))
    except ValueError:
        return None, "supreme_bad_date"
    sections = tagged_sections(body)
    lowers = [t for tag, t in sections if tag in ("원심판결", "원판결")]
    if not lowers:
        if any(tag in ("원심결정", "원결정", "원심명령") for tag, _ in sections):
            return None, "lower_is_decision"
        return None, "no_lower_line"
    if len(lowers) > 1:
        return None, "lower_multiple"
    lower, reason = parse_lower_line(lowers[0].split("\n\n")[0])
    if lower is None:
        return None, reason
    jumuns = [t for tag, t in sections if tag == "주문"]
    if not jumuns or not norm_ws(jumuns[0]):
        return None, "no_jumun"
    jumun = norm_ws(jumuns[0])
    outcome, reason = classify_jumun(jumun)
    if outcome == "other":
        return None, "jumun_" + reason if not reason.startswith("jumun_") else reason
    gap = (sdate - lower["date"]).days
    if gap < 2:
        return None, "dates_too_close_or_inverted"
    if gap > MAX_GAP_DAYS:
        return None, "implausible_gap"
    case_no = norm_ws(meta.get("사건번호", ""))
    if not case_no:
        return None, "supreme_no_case_no"
    truncated = len(jumun) > MAX_JUMUN
    return {
        "serial": meta.get("판례일련번호", ""),
        "field": field,
        "outcome_class": outcome,
        "case_name": clean_case_name(meta.get("사건명", "")),
        "supreme": {"case_no": case_no, "date": sdate, "source": meta.get("출처", "")},
        "lower": lower,
        "jumun": jumun[: MAX_JUMUN - 1].rstrip() + "…" if truncated else jumun,
        "jumun_truncated": truncated,
        "remand_history": bool(_REMAND.search(body)),
        "cutoff": lower["date"] + timedelta(days=gap // 2),
    }, None


def split_of(year):
    return "train" if year <= 2020 else ("dev" if year <= 2023 else "test")


def _hash(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def select_balanced(families, cap):
    """Keep at most as many affirmed as reversed families, under an optional total cap."""
    rev = sorted((f for f in families if f["outcome_class"] == "reversed"), key=lambda f: _hash(f["serial"]))
    aff = sorted((f for f in families if f["outcome_class"] == "affirmed"), key=lambda f: _hash(f["serial"]))
    n_aff = min(len(aff), len(rev))
    if cap is not None:
        n_aff = min(n_aff, cap // 2)
        rev = rev[: cap - n_aff]
    chosen = rev + aff[:n_aff]
    return sorted(chosen, key=lambda f: (f["supreme"]["date"], f["supreme"]["case_no"], f["serial"]))


# ---------------------------------------------------------------- cells

def r1_text(fam):
    lo = fam["lower"]
    return f"{lo['court']} {kdate(lo['date'])} 선고 {lo['case_no']} 판결."


def r2_text(fam):
    su = fam["supreme"]
    jumun = fam["jumun"] if fam["jumun"].endswith((".", "…")) else fam["jumun"] + "."
    return f"대법원 {kdate(su['date'])} 선고 {su['case_no']} 판결. 주문: {jumun}"


def render_text(fam, records, cutoff):
    lines = [f"{r['id']}: {r['text']}" for r in records]
    if fam["case_name"]:
        lines.append(f"사건명: {fam['case_name']}")
    if cutoff is not None:
        lines.append(f"{kdate(cutoff)}까지 선고된 판결만 사용한다.")
    lines.append(QUERY)
    return "\n".join(lines)


def build_cells(fam, family_id):
    """The four cells of one family, as JSON-ready dicts."""
    su, lo = fam["supreme"], fam["lower"]
    r1 = {"id": "R1", "kind": "lower", "date": lo["date"].isoformat(), "text": r1_text(fam)}
    r2 = {"id": "R2", "kind": "supreme", "date": su["date"].isoformat(), "text": r2_text(fam)}
    rev = fam["outcome_class"] == "reversed"
    out = []
    for cell in CELLS:
        has_cutoff, has_late = cell[1] == "1", cell[2] == "1"
        records = [r1, r2] if has_late else [r1]
        cutoff = fam["cutoff"] if has_cutoff else None
        gold = "set_aside" if (cell == "C01" and rev) else "stands"
        out.append({
            "case_id": f"{family_id}-{cell}",
            "family_id": family_id,
            "variant": cell,
            "field": fam["field"],
            "outcome_class": fam["outcome_class"],
            "case_name": fam["case_name"],
            "supreme": {"case_no": su["case_no"], "date": su["date"].isoformat(), "source": su["source"]},
            "lower": {"court": lo["court"], "date": lo["date"].isoformat(), "case_no": lo["case_no"]},
            "cutoff": cutoff.isoformat() if cutoff else None,
            "records": records,
            "late_records": ["R2"] if has_late else [],
            "after_cutoff": True,
            "remand_history": fam["remand_history"],
            "gold": gold,
            "leak_answer": "set_aside" if (cell == "C11" and rev) else None,
            "text": render_text(fam, records, cutoff),
            "answer": json.dumps({"lower_ruling": gold}, ensure_ascii=False),
        })
    return out


# ---------------------------------------------------------------- corpus scan / build

def iter_source(repo):
    """Yield (relative path, field) for candidate Supreme Court files, in sorted order."""
    repo = Path(repo)
    for field_dir in sorted(p for p in repo.iterdir() if p.is_dir() and not p.name.startswith(".")):
        sup = field_dir / "대법원"
        if not sup.is_dir():
            continue
        for name in sorted(os.listdir(sup)):
            if name.startswith("대법원_") and name.endswith(".md"):
                yield sup / name, field_dir.name


def collect(repo):
    families, excluded, seen = [], Counter(), set()
    n_files = 0
    for path, field in iter_source(repo):
        n_files += 1
        fam, reason = extract_family(path.read_text(encoding="utf-8", errors="replace"), field)
        if fam is None:
            excluded[reason] += 1
            continue
        key = (fam["supreme"]["case_no"], fam["supreme"]["date"], fam["lower"]["case_no"])
        if key in seen or not fam["serial"]:
            excluded["duplicate"] += 1
            continue
        seen.add(key)
        fam["path"] = str(path.relative_to(repo))
        families.append(fam)
    return families, excluded, n_files


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_revision(repo):
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build(repo, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    families, excluded, n_files = collect(repo)
    by_split = {s: [] for s in CAPS}
    for fam in families:
        by_split[split_of(fam["supreme"]["date"].year)].append(fam)
    manifest = {
        "name": "SOOK-Real/appeal",
        "source": SOURCE_URL,
        "source_revision": source_revision(repo),
        "source_files_scanned": n_files,
        "eligible_families": dict(sorted(Counter(f["outcome_class"] for f in families).items())),
        "exclusions": dict(sorted(excluded.items(), key=lambda kv: (-kv[1], kv[0]))),
        "split_rule": {"train": "supreme year <= 2020", "dev": "2021-2023", "test": ">= 2024"},
        "caps": CAPS,
        "cells": list(CELLS),
        "splits": {},
        "files": {},
    }
    index = []
    for split, fams in by_split.items():
        chosen = select_balanced(fams, CAPS[split])
        path = output / f"{split}.jsonl"
        n_cases = 0
        with path.open("w", encoding="utf-8") as f:
            for n, fam in enumerate(chosen, 1):
                fid = f"real-appeal-{split}-{n:05d}"
                index.append({"family_id": fid, "path": fam["path"], "outcome_class": fam["outcome_class"]})
                for row in build_cells(fam, fid):
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_cases += 1
        manifest["splits"][split] = {
            "eligible": dict(sorted(Counter(x["outcome_class"] for x in fams).items())),
            "families": dict(sorted(Counter(x["outcome_class"] for x in chosen).items())),
            "families_total": len(chosen),
            "cases": n_cases,
            "by_field": dict(sorted(Counter(x["field"] for x in chosen).items())),
            "remand_history": sum(x["remand_history"] for x in chosen),
            "jumun_truncated": sum(x["jumun_truncated"] for x in chosen),
            "case_name_missing": sum(not x["case_name"] for x in chosen),
        }
        manifest["files"][path.name] = {"sha256": sha256_file(path), "rows": n_cases}
    idx_path = output / "family_index.jsonl"
    with idx_path.open("w", encoding="utf-8") as f:
        for row in index:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest["files"][idx_path.name] = {"sha256": sha256_file(idx_path), "rows": len(index)}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------- validation / sampling

def validate(output):
    """Check invariants over the whole output.  Returns (n_families, list of error strings)."""
    errors, n_fam = [], 0
    for split in CAPS:
        path = Path(output) / f"{split}.jsonl"
        fams = {}
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                fams.setdefault(row["family_id"], {})[row["variant"]] = row
        for fid, cells in fams.items():
            n_fam += 1
            if set(cells) != set(CELLS):
                errors.append(f"{fid}: cells {sorted(cells)}")
                continue
            c00, c01, c10, c11 = (cells[c] for c in CELLS)
            rev = c00["outcome_class"] == "reversed"
            if c00["outcome_class"] not in ("reversed", "affirmed"):
                errors.append(f"{fid}: outcome_class")
            if c10["gold"] != c11["gold"] or c10["gold"] != "stands" or c00["gold"] != "stands":
                errors.append(f"{fid}: cutoff cells must agree on 'stands'")
            if (c01["gold"] != c00["gold"]) != rev:
                errors.append(f"{fid}: C01 vs C00")
            if c11["leak_answer"] != ("set_aside" if rev else None):
                errors.append(f"{fid}: leak_answer")
            lo, su = date.fromisoformat(c00["lower"]["date"]), date.fromisoformat(c00["supreme"]["date"])
            k = date.fromisoformat(c10["cutoff"])
            if not (lo < k < su) or c11["cutoff"] != c10["cutoff"] or c00["cutoff"] or c01["cutoff"]:
                errors.append(f"{fid}: cutoff ordering")
            if split_of(su.year) != split:
                errors.append(f"{fid}: split year")
            for c in cells.values():
                ids = [r["id"] for r in c["records"]]
                want = ["R1", "R2"] if c["variant"][2] == "1" else ["R1"]
                if ids != want or c["late_records"] != want[1:]:
                    errors.append(f"{c['case_id']}: records")
                r1 = c["records"][0]["text"]
                if kdate(lo) not in r1 or r1 not in c["text"]:
                    errors.append(f"{c['case_id']}: R1 date/text")
                if "R2" in ids and (kdate(su) not in c["records"][1]["text"] or c["records"][1]["text"] not in c["text"]):
                    errors.append(f"{c['case_id']}: R2 date/text")
                if ("까지 선고된 판결만 사용한다." in c["text"]) != (c["cutoff"] is not None):
                    errors.append(f"{c['case_id']}: cutoff sentence")
                if c["cutoff"] and kdate(k) + "까지" not in c["text"]:
                    errors.append(f"{c['case_id']}: cutoff date")
                if json.loads(c["answer"]) != {"lower_ruling": c["gold"]} or c["after_cutoff"] is not True:
                    errors.append(f"{c['case_id']}: answer")
                if c["case_id"] != f"{fid}-{c['variant']}":
                    errors.append(f"{c['case_id']}: case_id")
    return n_fam, errors


def sample_sources(repo, output, n, seed):
    """Print the full source 주문 of n random families (for a manual classification check)."""
    rows = [json.loads(line) for line in (Path(output) / "family_index.jsonl").open(encoding="utf-8")]
    for row in random.Random(seed).sample(rows, min(n, len(rows))):
        text = (Path(repo) / row["path"]).read_text(encoding="utf-8", errors="replace")
        _, body = parse_front_matter(text)
        secs = tagged_sections(body)
        lower = next((norm_ws(t) for tag, t in secs if tag in ("원심판결", "원판결")), "")
        jumun = next((norm_ws(t) for tag, t in secs if tag == "주문"), "")
        print(f"{row['family_id']}\t{row['outcome_class']}\t{row['path']}\n  원심: {lower[:200]}\n  주문: {jumun}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(DEFAULT_REPO))
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--validate", metavar="DIR", help="only validate an existing output directory")
    ap.add_argument("--sample", type=int, default=0, help="print N sampled source 주문 from --output")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.sample:
        sample_sources(args.repo, args.output, args.sample, args.seed)
        return 0
    if not args.validate:
        manifest = build(args.repo, args.output)
        print(json.dumps({k: manifest[k] for k in ("source_revision", "eligible_families", "exclusions", "splits")},
                         ensure_ascii=False, indent=2))
    n_fam, errors = validate(args.validate or args.output)
    print(f"validated {n_fam} families: {len(errors)} errors")
    for e in errors[:20]:
        print("  " + e)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

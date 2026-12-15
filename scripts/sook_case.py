"""SOOK-Case, steps 2-4: sample judgments, extract the dated facts, check them, build evaluation items.

  python scripts/sook_case.py sample  [--n 400]                       # CPU, any machine
  python scripts/sook_case.py extract --model <OpenRouter id>         # lab server (OPENROUTER_API_KEY)
  python scripts/sook_case.py check   --model <the same id>           # CPU: automatic checks + review.csv
  python scripts/sook_case.py items   --model <the same id>           # after the human review (review.csv)

The court's own citation fixes the applied version (step 1, scripts/build_sook_case.py). What it does
not give is the dated facts. An API model lists the events of the case with dates and verbatim quotes,
and names the event whose date decides which version applies. It reads the judgment with every version
notation removed ("(2010. 3. 31. 법률 제10221호로 개정되기 전의 것)", "구 "), so it cannot fit the facts
to the court's answer. Automatic checks: every quote occurs in the judgment, every date occurs in its
quote, and whether the anchor date lies in the applied version's window (the resolver's rule: the version
in force on the anchor date). A person then confirms the events and the anchor in review.csv; only
confirmed rows become items. The paper reports the share of confirmed rows where the rule reproduces the
court (and why the others differ), and model accuracy on the items.
"""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data/processed/sook_case"
JUDGMENTS = ROOT / "external/repos/precedent-kr"
MAX_CHARS = 9000  # about 6k tokens: room for the history table under an 8k context
VERSION_NOTE = re.compile(  # "(2010. 3. 31. 법률 제10221호로 개정되기 전의 것, ...)", "[위 대통령령 제17636호로 개정된 것]",
    # or the same in running text: anything that names a numbered amendment and a before/after version
    r"[(\[{]?[^()\[\]{}\n]{0,80}?제\s*\d+(?:-\d+)?\s*호[^()\[\]{}\n]{0,80}?"
    r"(?:되기\s*전의\s*것|된\s*것|된\s*후의\s*것|되기\s*전\s*의\s*것)[^()\[\]{}\n]{0,40}?(?:[)\]}]|(?=[,.]))")
OLD = re.compile(r"(?<![가-힣])구(?:\s+|(?=「))(?=「?\s*[가-힣·ㆍ ]{1,40}?(?:법률|법|령|규칙)[\s」(제])")
DATE = re.compile(r"(\d{4})\s*[.년]\s*(\d{1,2})\s*[.월]\s*(\d{1,2})\s*[.일]?")


def read(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8")]


def write(path, rows):
    with Path(path).open("w", encoding="utf-8") as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")


def mask(text):
    """The judgment without version notations or the "구" that marks a superseded statute."""
    return OLD.sub("", VERSION_NOTE.sub("", text))


def body(path):
    """The judgment text after the metadata block."""
    text = (JUDGMENTS / path).read_text(encoding="utf-8")
    return text.split("\n---", 2)[-1].strip() if text.startswith("---") else text


def article_name(row):
    fam, rest = row["article_key"].split("/", 1)
    kind, number = rest.split(":")
    return f"{fam}{'' if kind == '법률' else ' ' + kind} {number}"


def dates_in(text):
    return {f"{int(y):04d}-{int(m):02d}-{int(d):02d}" for y, m, d in DATE.findall(text)}


def squash(text):
    return re.sub(r"\s+", "", text or "")


# --------------------------------------------------------------------------- sample

def leftover(text):
    """Version notes the mask missed (the judgment is then left out)."""
    return len(re.findall(r"되기\s*전의?\s*것|개정된\s*것", mask(text)))


def sample(args):
    """One article per judgment, clean rows only, families capped, 2024+ decisions kept apart."""
    rows = [r for r in read(DATA / "candidates.jsonl")
            if r["amendment_changed_article"] and r["applied_from"] == r["applied_from_hi"] and r["date"]]
    by_judgment = {}
    for r in sorted(rows, key=lambda r: r["id"]):
        by_judgment.setdefault(r["judgment"], r)
    pool = [r for r in by_judgment.values() if len(body(r["judgment"])) <= MAX_CHARS and not leftover(body(r["judgment"]))]
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    recent = [r for r in pool if r["date"] >= "2024"]
    older = [r for r in pool if r["date"] < "2024"]
    cap, taken, per = args.n // 6, [], Counter()
    for r in recent[:args.n // 4] + older:  # a quarter from 2024+ when there are enough (contamination check)
        if len(taken) == args.n:
            break
        if per[r["family"]] < cap:
            taken.append(r)
            per[r["family"]] += 1
    write(DATA / "sample.jsonl", taken)
    print(f"sampled {len(taken)} of {len(pool)} judgments (<= {MAX_CHARS} chars); 2024+: "
          f"{sum(r['date'] >= '2024' for r in taken)}; by family {dict(per.most_common())}")


# --------------------------------------------------------------------------- extract

PROMPT = """다음은 한국 법원 판결문이다. 법령 판본 표시는 지웠다.
대상 조문: {article}

1. 이 조문을 이 사건에 적용할 때 어느 시점의 법령을 적용할지와 관련될 수 있는 사건(행위, 계약, 신고, 납세의무 성립, 과세기간, 처분, 재해 발생, 신청, 인가 등)을 날짜와 함께 모두 적어라. 사건마다 그 날짜가 나오는 판결문 문장을 그대로 옮겨 인용한다.
2. 그중 적용할 법령 판본을 정하는 기준이 되는 사건 하나를 고르고, 그 근거를 한 문장으로 적어라. 판결문에 근거 문장이 있으면 그대로 옮긴다.
날짜가 기간으로만 나오면(예: 2011년 제1기 과세기간, 1990 사업연도) 그 기간의 마지막 날을 날짜로 쓴다. 날짜가 판결문에 없으면 적지 않는다. 판결문에 없는 사실을 지어내지 않는다.

JSON 하나만 답한다:
{{"events": [{{"date": "YYYY-MM-DD", "event": "짧은 설명", "quote": "판결문 그대로"}}], "anchor": 사건 번호(0부터) 또는 null, "anchor_reason": "한 문장", "anchor_quote": "판결문 그대로" 또는 null}}

판결문:
{text}"""


# v2 (12/15, after the review of 140 v1 rows): v1 asked to turn a period into its last day, so the model wrote
# dates the judgment does not state, and it picked one anchor where the article applies per period or per
# transaction. v2 keeps only stated dates, abstains on those cases, and asks whether the court applied the
# article itself (not cited for comparison, history, or rejected).
PROMPT_V2 = """다음은 한국 법원 판결문이다. 법령 판본 표시는 지웠다.
대상 조문: {article}

1. 이 조문을 이 사건에 적용할 때 어느 시점의 법령을 적용할지와 관련될 수 있는 사건(행위, 계약, 신고, 납세의무 성립, 과세기간, 처분, 재해 발생, 신청, 인가 등)을 모두 적어라. 사건마다 판결문 문장을 그대로 옮겨 인용한다.
   - 판결문에 연·월·일이 모두 적힌 날짜만 date에 "YYYY-MM-DD"로 쓴다. "같은 해 12. 26."처럼 연도가 앞 문장에 있는 경우도 된다.
   - 연도, 월, 과세기간, 사업연도만 나오면 date는 null로 두고 period에 판결문 표현을 그대로 옮긴다. 기간의 마지막 날 등으로 날짜를 환산하거나 지어내지 않는다.
2. 이 조문을 법원이 이 사건에 직접 적용했는지 판단하라. 비교, 연혁 설명, 참조로만 인용했거나, 적용을 배척했거나, 개정된 뒤의 문언을 적용했다면 article_applied를 false로 둔다.
3. 적용할 판본을 정하는 기준 사건 하나를 고르고 근거를 한 문장으로 적어라. 판결문에 근거 문장이 있으면 그대로 옮긴다. 다음이면 anchor를 null로 두고 anchor_reason에 이유를 쓴다.
   - 이 조문의 적용이 여러 과세기간, 거래, 지급마다 따로 정해져 기준 사건이 하나가 아니다("여러 기간").
   - 기준 사건의 날짜가 판결문에 연·월·일로 나오지 않는다("날짜 없음").

JSON 하나만 답한다:
{{"article_applied": true 또는 false, "events": [{{"date": "YYYY-MM-DD" 또는 null, "period": "판결문 표현" 또는 null, "event": "짧은 설명", "quote": "판결문 그대로"}}], "anchor": 사건 번호(0부터) 또는 null, "anchor_reason": "한 문장", "anchor_quote": "판결문 그대로" 또는 null}}

판결문:
{text}"""
PROMPTS = {"v1": PROMPT, "v2": PROMPT_V2}


def picked_ids(path):
    """Ids with pick=1 in a review sheet."""
    with Path(path).open(encoding="utf-8-sig") as f:
        return {r["id"] for r in csv.DictReader(f) if r.get("pick", "").strip()}


def extract(args):
    from sook.llm import Generator
    from sook.lm.evaluate import cached
    rows = read(DATA / "sample.jsonl")
    if args.only_picked:
        keep = picked_ids(args.only_picked)
        rows = [r for r in rows if r["id"] in keep]
        print(f"{len(rows)} rows with pick=1 in {args.only_picked}")
    prompt = PROMPTS[args.prompt]
    items = [(r["id"], prompt.format(article=article_name(r), text=mask(body(r["judgment"])))) for r in rows]
    extra = json.loads(args.api_extra) if args.api_extra else {}
    state = {}

    def get_generate():
        state["g"] = state.get("g") or Generator(args.model, backend="openrouter", api_extra=extra)
        return state["g"]
    store = extraction_file(args.model, args.prompt)
    if store.exists():  # replies that do not parse (cut off, refused) are asked again; the rest are reused
        kept = [r for r in read(store) if parse(r["reply"]) is not None]
        dropped = sum(1 for _ in store.open(encoding="utf-8")) - len(kept)
        if dropped:
            write(store, kept)
            print(f"{len(kept)} saved replies reused; {dropped} that did not parse will be asked again")
    replies = cached(store, items, f"sook-case|{args.model}|{extra}", get_generate, args.max_tokens, "extract")
    print(f"{len(replies)} replies in {store}; usage {state['g'].usage if 'g' in state else 'all cached'}")
    print(f"next: python3 scripts/sook_case.py check --model {args.model} --prompt {args.prompt}")


def extraction_file(model, prompt="v1"):
    return DATA / f"extract-{model.replace('/', '_')}{'' if prompt == 'v1' else '-' + prompt}.jsonl"


def review_file(args):
    """v1 keeps review.csv; another prompt or model gets its own sheet, so a new run never touches review.csv."""
    if args.prompt == "v1" and not getattr(args, "extractions", None):
        return DATA / "review.csv"
    name = args.model.replace("/", "_") if args.model else Path(args.extractions).stem
    return DATA / f"review-{name}-{args.prompt}.csv"


# --------------------------------------------------------------------------- check

def parse(reply):
    from sook.lm.evaluate import last_json
    obj = last_json(reply)
    return obj if isinstance(obj, dict) and isinstance(obj.get("events"), list) else None


CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"


def cited_paragraph(row):
    """The paragraph number cited right after the article ("… 제85조의2 제1항 …"), or None."""
    passage, cite = row.get("passage", ""), row.get("citation", "")
    at = passage.find(cite)
    m = re.match(r"\s*제\s*(\d+)\s*항", passage[at + len(cite):] if at >= 0 else "")
    return int(m.group(1)) if m else None


def paragraph(text, k):
    """Paragraph k (①…) of an article text; the whole text when it has no numbered paragraphs."""
    if k is None or CIRCLED[0] not in text or k > len(CIRCLED):
        return squash(text)
    at = text.find(CIRCLED[k - 1])
    if at < 0:
        return None
    nxt = [text.find(c, at + 1) for c in CIRCLED[k:]]
    nxt = [n for n in nxt if n > at]
    return squash(text[at:min(nxt) if nxt else len(text)])


SURE = {"main_clause", "frontmatter"}  # effective dates the parser read without an exception or a gap


def possibly_in_force(versions, day):
    """[(version, certain)] of the versions that may be in force on `day`. A version is ruled out once a
    later one has surely taken effect by `day` (a single, parsed effective date on or before it); dates
    the parser could not pin down (exceptions for part of the article, unparsed provisos) leave the
    earlier text possible."""
    out = []
    for i, v in enumerate(versions):
        later = versions[i + 1:]
        if v["lo"] > day or any(w["hi"] and w["hi"] <= day and w["basis"] in SURE for w in later):
            continue
        certain = v["hi"] is not None and v["hi"] <= day and all(w["lo"] > day for w in later)
        out.append((v, certain))
    return out


def date_ok(date, quote, derived=True):
    """The date occurs in the quote in full, or as month and day with its year elsewhere in the quote
    ("같은 해 12. 26."), or (derived, v1 only) as the year of a period the model resolved to its last day."""
    if not isinstance(date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        return False
    if date in dates_in(quote):
        return True
    y, m, d = date.split("-")
    month_day = {f"{int(a):02d}-{int(b):02d}" for a, b in re.findall(r"(\d{1,2})\s*[.월]\s*(\d{1,2})\s*[.일]", quote)}
    if f"{m}-{d}" in month_day:
        return True
    return derived and (m, d) in {("06", "30"), ("12", "31"), ("03", "31"), ("09", "30")} and y in quote


def check_row(row, obj, text, versions=None, prompt="v1"):
    """Automatic checks of one extraction against the masked judgment and the article's history.

    status: unparsed | not_applied (v2: the court did not apply this article itself) | no_anchor |
    anchor_not_in_text | consistent (the applied version is in force on the
    anchor date) | consistent_uncertain (it may be: the switch date is a range) | equivalent (another version
    is in force, but the cited paragraph reads the same as in the applied version: courts cite the last
    text before the amendment) | inconsistent."""
    plain = squash(text)
    out = {"parsed": obj is not None}
    if obj is None:
        return {**out, "status": "unparsed"}
    events = [e for e in obj["events"] if isinstance(e, dict)]
    v1 = prompt == "v1"

    def bad_event(e):  # v2: an undated event (a period quoted as such) is fine, a made-up date is not
        if squash(e.get("quote")) not in plain:
            return True
        if e.get("date") is None and not v1:
            return False
        return not date_ok(e.get("date"), e.get("quote") or "", derived=v1)
    bad = [i for i, e in enumerate(events) if bad_event(e)]
    out.update(events=len(events), bad_events=bad)
    if not v1 and obj.get("article_applied") is False:
        return {**out, "status": "not_applied"}
    a = obj.get("anchor")
    if not isinstance(a, int) or not 0 <= a < len(events) or (not v1 and events[a].get("date") is None):
        return {**out, "status": "no_anchor"}
    day = events[a].get("date")
    if a in bad:
        return {**out, "status": "anchor_not_in_text", "anchor_date": day}
    if versions is None:  # the window alone
        inside = row["applied_from"] <= day and (row["applied_until"] is None or day < row["applied_until"])
        return {**out, "status": "consistent" if inside else "inconsistent", "anchor_date": day}
    live = possibly_in_force(versions, day)
    out.update(anchor_date=day, in_force=[v["id"] for v, _ in live])
    hit = [c for v, c in live if v["id"] == row["applied"]]
    if hit:
        return {**out, "status": "consistent" if hit[0] and len(live) == 1 else "consistent_uncertain"}
    applied = next(v for v in versions if v["id"] == row["applied"])
    k = cited_paragraph(row)
    want = paragraph(applied["text"], k)
    if live and want is not None and all(paragraph(v["text"], k) == want for v, _ in live):
        return {**out, "status": "equivalent", "paragraph": k}
    return {**out, "status": "inconsistent", "paragraph": k}


def check(args):
    rows = {r["id"]: r for r in read(DATA / "sample.jsonl")}
    replies = {r["id"]: r["reply"] for r in read(args.extractions or extraction_file(args.model, args.prompt))}
    timelines = load_timelines({r["article_key"] for r in rows.values()})
    results, sheet = Counter(), []
    for i, row in rows.items():
        if i not in replies:
            continue
        text = mask(body(row["judgment"]))
        obj = parse(replies[i])
        res = check_row(row, obj, text, timelines[row["article_key"]], args.prompt)
        results[res["status"]] += 1
        events = obj["events"] if obj else []
        a = obj.get("anchor") if obj else None
        anchor = events[a] if isinstance(a, int) and 0 <= a < len(events) and isinstance(events[a], dict) else {}
        sheet.append({
            "id": i, "status": res["status"], "case_no": row["case_no"], "court": row["court"], "decided": row["date"],
            "link": row["source"], "article": article_name(row), "applied_window": f"{row['applied_from']} ~ {row['applied_until'] or ''}",
            "amendment": f"제{row['amendment_no']}호 ({row['amendment_promulgated']} 공포, {row['amendment_effective']} 시행)",
            "in_force_on_anchor": " ".join(x.split("@")[-1] for x in res.get("in_force", [])),
            "applied_version": row["applied"].split("@")[-1], "cited_paragraph": res.get("paragraph") or "",
            "anchor_date": anchor.get("date", ""), "anchor_event": anchor.get("event", ""), "anchor_quote": anchor.get("quote", ""),
            "anchor_reason": (obj or {}).get("anchor_reason", ""),
            "events": " | ".join(f"{e.get('date') or e.get('period') or '?'} {e.get('event')}" for e in events
                                 if isinstance(e, dict)),
            "events_ok": "", "anchor_ok": "", "why_differs": "", "note": ""})
    order = {"inconsistent": 0, "equivalent": 1, "consistent_uncertain": 2, "consistent": 3}
    # a run on the picked rows only (extract --only-picked) reviews all of them
    picked = {s["id"] for s in sheet} if len(sheet) <= sum(PICK.values()) else pick_rows(sheet, PICK)
    for s in sheet:
        s["pick"] = "1" if s["id"] in picked else ""
    sheet = [{k: s[k] for k in ("id", "status", "pick")} | s for s in sheet]
    sheet.sort(key=lambda s: (order.get(s["status"], 2), not s["pick"], draw(s["id"])))
    path = review_file(args)
    carried = carry_review(sheet, path)
    if args.prev:
        add_previous(sheet, args.prev)
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(sheet[0]))
        w.writeheader()
        w.writerows(sheet)
    print(json.dumps(dict(results), ensure_ascii=False), f"-> {path}"
          + (f" ({carried} rows keep their earlier review)" if carried else ""))
    print("review: events_ok and anchor_ok as Y/N; why_differs for inconsistent rows "
          f"({', '.join(WHY)}); equivalent rows: confirm the cited paragraph")
    print(f"review the rows with pick=1 first ({len(picked)}: a fixed random sample per status, {PICK}); "
          "items weights each status by its size, so the rule agreement it reports is not skewed by the sample")


# rows to review per status: a fixed random draw, so the rule agreement can be estimated per status and weighted
PICK = {"consistent": 60, "consistent_uncertain": 20, "equivalent": 20, "inconsistent": 40}


def draw(i):
    return hashlib.sha256(f"sook-case/review/{i}".encode()).hexdigest()


def pick_rows(sheet, quota):
    """Ids of the first quota[status] rows of each status in a fixed random order."""
    out = set()
    for status, k in quota.items():
        out |= {s["id"] for s in sorted((s for s in sheet if s["status"] == status), key=lambda s: draw(s["id"]))[:k]}
    return out


AGREE = ("consistent", "consistent_uncertain", "equivalent")


def both_y(v):
    return v["events_ok"].strip().upper() == "Y" and v["anchor_ok"].strip().upper() == "Y"


# why_differs tags for inconsistent rows. link: our citation-to-version link is wrong (the court applied another
# article or the amended text), so the row has no valid gold. unpinned: "개정되기 전의 것" does not fix one version,
# so the anchor-date version is not ruled out (no evidence against the rule, gold ambiguous).
WHY = ("transitional", "retroactive", "lenity", "unpinned", "link", "extraction", "other")
NO_GOLD = ("link", "unpinned")


def rule_agreement(verdicts):
    """Share of correctly extracted, correctly linked rows whose anchor-date version is the court's, estimated per
    status from the reviewed rows and weighted by the number of rows of that status. strict counts an unpinned row
    as a disagreement; compatible counts it as agreeing. Returns (strict, compatible, {status: (reviewed, both Y,
    rows)}); the estimates are None until every status has reviewed rows."""
    per, valid, unpinned = {}, {}, {}
    for status in AGREE + ("inconsistent",):
        rows = [v for v in verdicts if v["status"] == status]
        seen = [v for v in rows if v["events_ok"].strip() and v["anchor_ok"].strip()]
        ok = [v for v in seen if both_y(v)]
        per[status] = (len(seen), len(ok), len(rows))
        w = len(rows) / len(seen) if seen else 0.0
        valid[status] = w * sum(v["why_differs"].strip() != "link" for v in ok)
        unpinned[status] = w * sum(v["why_differs"].strip() == "unpinned" for v in ok)
    if any(n and not seen for seen, _, n in per.values()):
        return None, None, per
    total = sum(valid.values())
    if not total:
        return None, None, per
    agree = sum(valid[s] for s in AGREE)
    return agree / total, (agree + unpinned["inconsistent"]) / total, per


REVIEW = ("events_ok", "anchor_ok", "why_differs", "note")


PREV = ("status", "anchor_date", "events_ok", "anchor_ok", "why_differs", "note")


def add_previous(sheet, path):
    """Columns prev_* with another sheet's status, anchor date and review of the same row (e.g. the v1 review
    next to a v2 extraction), for reference only: the new row is reviewed on its own."""
    with Path(path).open(encoding="utf-8-sig") as f:
        old = {r["id"]: r for r in csv.DictReader(f)}
    for row in sheet:
        prev = old.get(row["id"], {})
        row.update({f"prev_{k}": prev.get(k, "") for k in PREV})


def carry_review(sheet, path=None):
    """Copy the person's columns from the existing sheet at `path` into the new sheet (same id and anchor date),
    so re-running check never erases a review; the earlier sheet is kept as <name>.prev.csv."""
    path = path or DATA / "review.csv"
    if not path.exists():
        return 0
    with path.open(encoding="utf-8-sig") as f:
        old = {r["id"]: r for r in csv.DictReader(f)}
    path.replace(path.with_suffix(".prev.csv"))
    n = 0
    for row in sheet:
        prev = old.get(row["id"])
        if prev and prev.get("anchor_date", "") == row["anchor_date"] and any(prev.get(k) for k in REVIEW):
            row.update({k: prev.get(k, "") for k in REVIEW})
            n += 1
    return n


def load_timelines(keys):
    out = {}
    with (DATA / "timelines.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if any(f'"{k}"' in line[:200] for k in keys):
                t = json.loads(line)
                if t["article_key"] in keys:
                    out[t["article_key"]] = t["versions"]
    return out


# --------------------------------------------------------------------------- items

def history(versions, until):
    """The article's versions promulgated on or before `until`, as the table the model reads."""
    rows = []
    for k, v in enumerate([v for v in versions if v["promulgated"] <= until], 1):
        start = v["lo"] if v["hi"] in (None, v["lo"]) else f"{v['lo']}~{v['hi']}"
        rows.append((f"v{k}", v["id"], v["promulgated"], start, v["status"]))
    return rows


def items(args):
    rows = {r["id"]: r for r in read(DATA / "sample.jsonl")}
    replies = {r["id"]: r["reply"] for r in read(args.extractions or extraction_file(args.model, args.prompt))}
    timelines = load_timelines({r["article_key"] for r in rows.values()})
    with Path(args.review or review_file(args)).open(encoding="utf-8-sig") as f:
        verdicts = {r["id"]: r for r in csv.DictReader(f)}
    out, agree, dropped = [], Counter(), Counter()
    for i, v in verdicts.items():
        if not both_y(v):
            continue
        if v["status"] == "inconsistent" and v["why_differs"].strip() in NO_GOLD:
            dropped[v["why_differs"].strip()] += 1  # no valid or no single gold version: not an item
            continue
        row, obj = rows[i], parse(replies[i])
        table = history(timelines[row["article_key"]], row["date"])
        res = check_row(row, obj, mask(body(row["judgment"])), timelines[row["article_key"]], args.prompt)
        ok = {row["applied"]} | (set(res.get("in_force", [])) if res["status"] in ("equivalent", "consistent_uncertain") else set())
        gold = [k for k, _id, *_ in table if _id in ok]  # the court's version and any that reads the same then
        events = [e for e in obj["events"] if isinstance(e, dict)]
        agree["consistent" if v["status"] in ("consistent", "consistent_uncertain", "equivalent") else v["status"]] += 1
        out.append({"id": i, "article": article_name(row), "decided": row["date"], "events": events,
                    "anchor": obj["anchor"], "history": [dict(zip(("version", "id", "promulgated", "effective", "status"), t)) for t in table],
                    "gold": gold, "rule_agrees": v["status"] in ("consistent", "consistent_uncertain", "equivalent"),
                    "status": v["status"], "why_differs": v["why_differs"],
                    "recent": row["date"] >= "2024"})
    write(DATA / ("items.jsonl" if args.prompt == "v1" else f"items-{args.prompt}.jsonl"), out)
    n = len(out)
    print(f"{n} confirmed items; the version in force on the anchor date is the court's in "
          f"{agree['consistent']} ({100 * agree['consistent'] / max(1, n):.1f}%; not weighted); "
          f"why the others differ: {dict(Counter(o['why_differs'] for o in out if not o['rule_agrees']))}")
    if dropped:
        print(f"left out of the items (inconsistent, both Y): {dict(dropped)}")
    strict, compatible, per = rule_agreement(list(verdicts.values()))
    print("reviewed / both Y / rows per status:", {s: per[s] for s in per})
    if strict is None:
        print("rule agreement: needs reviewed rows in every status")
    else:
        print(f"rule agreement among correctly extracted and linked rows, weighted by status: {100 * strict:.1f}% "
              f"(strict); {100 * compatible:.1f}% counting unpinned citations as compatible")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=400)
    s.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("extract")
    e.add_argument("--model", required=True)
    e.add_argument("--api-extra", default='{"temperature": 0}')
    e.add_argument("--max-tokens", type=int, default=8192,
                   help="reasoning models spend part of this before the JSON; 2048 cut half the replies off (12/14)")
    e.add_argument("--prompt", choices=sorted(PROMPTS), default="v1")
    e.add_argument("--only-picked", type=Path, help="extract only the rows with pick=1 in this review sheet")
    for name in ("check", "items"):
        c = sub.add_parser(name)
        g = c.add_mutually_exclusive_group(required=True)
        g.add_argument("--model", help="the OpenRouter id given to extract")
        g.add_argument("--extractions", type=Path, help="an extraction file")
        c.add_argument("--prompt", choices=sorted(PROMPTS), default="v1")
        if name == "check":
            c.add_argument("--prev", type=Path, help="another review sheet whose verdicts are shown as prev_* columns")
        else:
            c.add_argument("--review", type=Path, help="default: review.csv for v1, review-<model>-<prompt>.csv else")
    args = ap.parse_args(argv)
    {"sample": sample, "extract": extract, "check": check, "items": items}[args.cmd](args)


if __name__ == "__main__":
    main()

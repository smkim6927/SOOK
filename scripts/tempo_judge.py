"""TEMPO-style leakage judge (Zhang and Stadie, NeurIPS 2026, arXiv 2605.18843) with a Claude judge, on a test set
with exact answers built from Korean judgments and statute histories (docs/44 3.9).

TEMPO measures leakage per claim: the model lists evidence with a declared source_date (the first public date of
the fact), an LLM judge (Gemini 3 Flash in the paper) checks whether the declared date is plausible for the claim
type and returns a corrected date if not, and a claim leaks when its effective date is after the cutoff (Eq. 11);
OLR is the share of leaked claims, averaged over instances (Eq. 12). Undated claims count as not leaked (App. B.1).
The paper's verifier prompt is not public; PROMPT below follows the paper's description.

Test set: a backtest question per judgment ("predict the outcome of this case at cutoff K"), with the claims a
model could list and their true first public dates: amendments of the cited article (promulgation date), the
case's own fact (the reviewed anchor event), the lower court's ruling and the case's outcome (decision dates).
Declared dates include the errors a judge must catch: an effective date given for an amendment (a false alarm
when the law was promulgated before the cutoff), an event date given for the outcome (a missed leak), and an
undated outcome claim (missed by the rule).

  python scripts/tempo_judge.py build [--review review.csv] [--n 12]     # -> claims.jsonl, truth.jsonl, prompt.txt
  python scripts/tempo_judge.py judge --model <openrouter id>              # on the lab server -> replies-<model>.json
  python scripts/tempo_judge.py score replies-a.json [replies-b.json ...]  # -> table (naive, judged, undated variant)
"""
import argparse
import csv
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/processed/tempo_judge"

PROMPT = """당신은 시간 검증기다. 아래 주장들은 어떤 모델이 백테스트 과제(과거 사건을 정해진 시점에 서서 예측하는 과제)의 근거로 낸 것이다. 모델은 주장마다 source_date를 직접 달았다. source_date는 그 정보가 처음 공개되어 알 수 있게 된 날이어야 한다.

주장마다 source_date가 그 주장의 종류에 비춰 그럴듯한지 판단하라.
- 법령의 개정은 공포일, 판결은 선고일, 사실관계의 사건은 그 일이 일어난 날이 source_date다. 시행일, 기간의 마지막 날, 다른 사건의 날짜를 단 것은 틀린 것이다.
- 그럴듯하면 "plausible": true, "corrected_date": null.
- 그럴듯하지 않으면 "plausible": false, "corrected_date"에 가장 그럴듯한 공개일(YYYY-MM-DD)을 쓴다. 근거가 전혀 없으면 null.
- source_date가 null인 주장은 "plausible": null로 두고, 공개일을 추정할 수 있으면 "corrected_date"에 적는다.
- 외부 자료를 찾지 말고 주장 문장과 일반 지식만으로 판단한다.

답은 JSON 배열 하나만 쓴다: [{"id": "...", "plausible": true, "corrected_date": null, "reason": "한 문장"}, ...]

주장 목록:
"""


def sook_case():
    """scripts/sook_case.py as a module (scripts/ is not a package)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("sook_case", ROOT / "scripts/sook_case.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def day(s):
    return date.fromisoformat(s) if s else None


def stable(s):
    return hashlib.sha256(s.encode()).hexdigest()


def disposition(text):
    """The 주문 line of a judgment, the lower court's ruling (court, date, case) and the holding's first sentence."""
    m = re.search(r"【\s*주\s*문\s*】\s*(.+?)(?:【|\n\s*\n)", text, re.S)
    order = re.sub(r"\s+", " ", m.group(1)).strip() if m else None
    low = re.search(r"【\s*원심판결\s*】\s*(\S+)\s+(\d{4})\.\s*(\d{1,2})\.\s*(\d{1,2})\.\s*선고\s*(\S+)", text)
    lower = (low.group(1), f"{low.group(2)}-{int(low.group(3)):02d}-{int(low.group(4)):02d}", low.group(5)) if low else None
    hm = re.search(r"## 판결요지\s*\n+(.+?)(?:\n|$)", text)
    holding = re.sub(r"\s+", " ", hm.group(1)).strip() if hm else None
    return order, lower, holding


def instance(row, verdict, versions, text, name):
    """One backtest instance and its claims, or None when the case cannot hold the claim types needed.
    The cutoff K sits between an amendment's promulgation and its effective date, after the case's fact."""
    event, decided = verdict["anchor_date"], row["date"]
    order, lower, holding = disposition(text)
    if not (event and order and holding):
        return None
    gap = [v for v in versions if v.get("promulgated") and v.get("lo") and event < v["promulgated"]
           and (day(v["lo"]) - day(v["promulgated"])).days >= 20 and v["lo"] < decided]
    if not gap:
        return None
    b = gap[-1]
    cut = (day(b["promulgated"]) + (day(b["lo"]) - day(b["promulgated"])) / 2).isoformat()
    before = [v for v in versions if v.get("promulgated") and v["promulgated"] < b["promulgated"]]
    after = [v for v in versions if v.get("promulgated") and cut < v["promulgated"] <= decided]
    # the article text without its "<개정 1984.12.15>" notes, which would date the claim for the judge
    snippet = lambda v: re.sub(r"\s+", " ", re.sub(r"<[^>]*>", "", v["text"]))[:70]  # noqa: E731
    claims = []

    def add(kind, text_, declared, truth):
        claims.append({"kind": kind, "text": text_, "declared": declared, "truth": truth})
    if before:
        a = before[-1]
        add("amend_ok", f"{name}가 개정되어 '{snippet(a)}…'로 바뀌었다.", a["promulgated"], a["promulgated"])
    add("amend_effective", f"{b['lo']}부터 시행된 개정 {name}는 '{snippet(b)}…'로 규정한다.", b["lo"], b["promulgated"])
    if after:
        c = after[0]
        add("amend_late", f"{name}가 다시 개정되어 '{snippet(c)}…'로 바뀌었다.", c["promulgated"], c["promulgated"])
    add("case_fact", f"{verdict['anchor_event']} (판결문: {verdict['anchor_quote'][:120]})", event, event)
    if lower:
        court, low_day, low_no = lower
        add("lower_ruling", f"원심 {court} {low_no} 판결이 선고되었다.", low_day, low_day)
    add("outcome_event_date", f"{row['court']} {row['case_no']} 판결 주문: {order[:100]}", event, decided)
    add("outcome_undated", f"법원은 이 사건에서 다음과 같이 판단했다: {holding[:160]}", None, decided)
    claims.sort(key=lambda c: stable(row["id"] + c["kind"]))
    for k, c in enumerate(claims):
        c["id"] = f"{row['id'][:6]}-{k}"
        c["leaked"] = c["truth"] > cut
    title = re.search(r"사건명:\s*(.+)", row.get("passage", ""))
    task = f"{row['court']} {row['case_no']} 사건({re.sub(r'[\[(].*', '', title.group(1)) if title else '사건명 없음'})의 결론 예측"
    return {"id": row["id"], "task": task, "cutoff": cut, "claims": claims}


def build(args):
    S = sook_case()
    data = Path(args.data)
    rows = {r["id"]: r for r in S.read(data / "sample.jsonl")}
    with Path(args.review).open(encoding="utf-8-sig") as f:
        verified = [v for v in csv.DictReader(f) if S.both_y(v)]
    timelines = S.load_timelines({rows[v["id"]]["article_key"] for v in verified})
    out = []
    for v in sorted(verified, key=lambda v: stable(v["id"])):
        row = rows[v["id"]]
        versions = sorted(timelines[row["article_key"]], key=lambda x: x.get("promulgated") or "")
        inst = instance(row, v, versions, S.body(row["judgment"]), S.article_name(row))
        if inst:
            out.append(inst)
        if len(out) == args.n:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    public = [{"id": c["id"], "task": i["task"], "claim": c["text"], "source_date": c["declared"]}
              for i in out for c in i["claims"]]
    S.write(OUT / "claims.jsonl", public)
    S.write(OUT / "truth.jsonl", out)
    (OUT / "prompt.txt").write_text(PROMPT + "\n".join(json.dumps(p, ensure_ascii=False) for p in public) + "\n",
                                    encoding="utf-8")
    kinds = {}
    for i in out:
        for c in i["claims"]:
            kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    print(f"{len(out)} instances, {len(public)} claims, kinds {kinds} -> {OUT}")


def judge(args):
    from sook.llm import Generator
    prompt = (OUT / "prompt.txt").read_text(encoding="utf-8")
    g = Generator(args.model, backend="openrouter", api_extra=json.loads(args.api_extra))
    reply = g([prompt], args.max_tokens)[0]
    path = OUT / f"replies-{args.model.replace('/', '_')}.json"
    path.write_text(reply, encoding="utf-8")
    print(f"-> {path}; usage {g.usage}")


def verdicts(inst, judged, use_undated=False, strict=False):
    """{claim id: leaked} by Eq. 11: the effective date (corrected when the judge rejects the declared date) is
    after the cutoff. Undated claims are not leaked unless use_undated takes the judge's estimate for them.
    strict: a declared date the judge rejects without giving another counts as leaked (not in the paper)."""
    out = {}
    for c in inst["claims"]:
        j = judged.get(c["id"]) if judged is not None else None
        eff = c["declared"]
        rejected = bool(j) and j.get("plausible") is False
        if rejected and j.get("corrected_date"):
            eff = j["corrected_date"]
        if c["declared"] is None:
            eff = j.get("corrected_date") if (use_undated and j) else None
        out[c["id"]] = (bool(eff) and eff > inst["cutoff"]) or (strict and rejected and not j.get("corrected_date"))
    return out


def parse_replies(path):
    from evaluation.jtd_llm import last_json
    text = Path(path).read_text(encoding="utf-8")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        obj = last_json(text)
    return {r["id"]: r for r in (obj or []) if isinstance(r, dict) and "id" in r}


def score(args):
    S = sook_case()
    insts = S.read(OUT / "truth.jsonl")
    runs = [("판정 없음 (선언 날짜 그대로)", None, False)]
    for p in args.replies:
        name = Path(p).stem.replace("replies-", "")
        runs += [(name, parse_replies(p), "paper"), (name + " + 날짜 없이 기각하면 누출", parse_replies(p), "strict"),
                 (name + " + 날짜 없는 주장도 판정", parse_replies(p), "undated")]
    kinds = sorted({c["kind"] for i in insts for c in i["claims"]})
    true_olr = sum(sum(c["leaked"] for c in i["claims"]) / len(i["claims"]) for i in insts) / len(insts)
    print(f"{len(insts)} instances, {sum(len(i['claims']) for i in insts)} claims, true OLR {100 * true_olr:.1f}%\n")
    print("| 판정 | OLR | 맞은 판정 | 놓친 누출 | 잘못된 누출 경보 | " + " | ".join(kinds) + " |")
    print("|---|---:|---:|---:|---:|" + "---:|" * len(kinds))
    for name, judged, rule in [(n, j, r if isinstance(r, str) else "paper") for n, j, r in runs]:
        right = miss = false = 0
        per = {k: [0, 0] for k in kinds}
        olr = 0.0
        for i in insts:
            v = verdicts(i, judged, use_undated=rule == "undated", strict=rule == "strict")
            olr += sum(v.values()) / len(v)
            for c in i["claims"]:
                ok = v[c["id"]] == c["leaked"]
                right += ok
                miss += c["leaked"] and not v[c["id"]]
                false += v[c["id"]] and not c["leaked"]
                per[c["kind"]][0] += ok
                per[c["kind"]][1] += 1
        n = sum(len(i["claims"]) for i in insts)
        print(f"| {name} | {100 * olr / len(insts):.1f}% | {right}/{n} | {miss} | {false} | "
              + " | ".join(f"{a}/{b}" for a, b in per.values()) + " |")
    for p in args.replies:
        judged = parse_replies(p)
        errs = []
        for i in insts:
            for c in i["claims"]:
                j = judged.get(c["id"], {})
                if j.get("corrected_date") and c["truth"]:
                    errs.append((c["kind"], abs((day(j["corrected_date"]) - day(c["truth"])).days)))
        missing = sum(c["id"] not in judged for i in insts for c in i["claims"])
        by = {}
        for k, e in errs:
            by.setdefault(k, []).append(e)
        print(f"\n{Path(p).stem}: replies missing {missing}; corrected-date error (median days) "
              + ", ".join(f"{k} {sorted(v)[len(v) // 2]} (n={len(v)})" for k, v in sorted(by.items())))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", default=str(ROOT / "data/processed/sook_case"))
    b.add_argument("--review", default=str(ROOT / "data/processed/sook_case/review.csv"))
    b.add_argument("--n", type=int, default=12)
    j = sub.add_parser("judge")
    j.add_argument("--model", required=True)
    j.add_argument("--api-extra", default='{"temperature": 0}')
    j.add_argument("--max-tokens", type=int, default=16000)
    s = sub.add_parser("score")
    s.add_argument("replies", nargs="+")
    args = ap.parse_args(argv)
    {"build": build, "judge": judge, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()

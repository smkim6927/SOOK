"""Deterministic task generators over Korean statute article timelines.

Every gold label is computed by `corpus.governing_version` from source metadata.  Items whose
gold is undecidable ("ambiguous") are dropped and counted, never guessed.

Tasks
  T1 version-at-date   (article, d)            -> version in force on d
  T2 as-known          (article, d, o)         -> version a reader at o would consider in force on d
  T3 joint version     (법률 article, 시행령 article citing it, d) -> version vector
  T4 anchor            case events + 행정기본법 제14조 default rule -> version vector at the anchor date
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, timedelta
import random
import re

from .corpus import article_sort_key, governing_version

SPLITS = ("train", "dev", "test")
DAY = timedelta(days=1)


# --------------------------------------------------------------------------- splits


def assign_splits(families, seed, dev_frac=0.15, test_frac=0.2, test=None, dev=None):
    """Hold out whole statutes (families): returns {family: split}."""
    families = sorted(families)
    rng = random.Random(f"split-{seed}")
    order = families[:]
    rng.shuffle(order)
    if test is None:
        test = order[:max(1, round(len(order) * test_frac))]
    rest = [f for f in order if f not in test]
    if dev is None:
        dev = rest[:max(1, round(len(order) * dev_frac))]
    return {f: "test" if f in test else "dev" if f in dev else "train" for f in families}


# --------------------------------------------------------------------------- helpers


class Context:
    def __init__(self, corpus, seed):
        self.corpus = corpus
        self.rng = random.Random(seed)
        self.excluded = Counter()
        self.file_titles = {}
        for fv in corpus.file_versions:
            self.file_titles[(fv.family, fv.kind)] = fv.title
        self.first_promulgation = {}
        for fv in corpus.file_versions:
            key = f"{fv.family}/{fv.kind}"
            self.first_promulgation.setdefault(key, fv.promulgated)

    def label(self, article_key):
        versions = self.corpus.timelines[article_key]
        last = versions[-1]
        title = self.file_titles[(last.family, last.kind)]
        named = next((v.title for v in reversed(versions) if v.title), "")
        return f"「{title}」 {last.number}" + (f"({named})" if named else "")

    def gold(self, task, article_key, day, observed=None):
        """(status, version_id) or None when undecidable (counted in `excluded`)."""
        versions = self.corpus.timelines[article_key]
        status, version = governing_version(versions, day, observed)
        if status == "ambiguous":
            self.excluded[f"{task}:ambiguous_effective"] += 1
            return None
        file_key = article_key.split(":")[0]
        if not self.corpus.history_complete.get(file_key, False):
            # history starts with a 전부개정: what preceded the first recorded version is unknown
            first = self.first_promulgation[file_key]
            if (status == "not_yet" and day < first) or (observed is not None and observed < first):
                self.excluded[f"{task}:before_recorded_history"] += 1
                return None
        return status, version.version_id if version else None

    def candidates(self, article_key):
        return [v.version_id for v in self.corpus.timelines[article_key]]


def _iso(day):
    return day.isoformat()


def _fmt(day):
    return f"{day.year}년 {day.month}월 {day.day}일"


def _base(task, family, splits, idx):
    return {"id": f"{task}-{family}-{idx:06d}", "task": task, "family": family, "split": splits[family]}


# --------------------------------------------------------------------------- T1


def generate_t1(ctx, splits):
    items = []
    for key in sorted(ctx.corpus.timelines, key=_key_order):
        versions = ctx.corpus.timelines[key]
        probes = []
        first = versions[0]
        probes.append((first.lo - timedelta(days=ctx.rng.randint(30, 365)), "before_first"))
        for i, v in enumerate(versions):
            if v.effective_from is None:
                continue
            e = v.effective_from
            probes += [(e - DAY, "day_before"), (e, "day_of"), (e + DAY, "day_after")]
            nxt = next((w.lo for w in versions[i + 1:]), None)
            end = nxt if nxt else e + timedelta(days=730)
            if (end - e).days > 4:
                probes.append((e + timedelta(days=ctx.rng.randint(2, (end - e).days - 2)), "middle"))
        seen = set()
        for day, kind in probes:
            if day in seen:
                continue
            seen.add(day)
            g = ctx.gold("T1", key, day)
            if g is None:
                continue
            item = _base("T1", first.family, splits, len(items))
            item.update(article_key=key, article=ctx.label(key), file_kind=first.kind, date=_iso(day),
                        date_type=kind, gold=g[1], gold_status=g[0], candidates=ctx.candidates(key))
            items.append(item)
    return items


def _key_order(key):
    file_key, number = key.split(":")
    return file_key, article_sort_key(number)


# --------------------------------------------------------------------------- T2


def generate_t2(ctx, splits):
    """Bitemporal probes around each amendment with a determined effective date."""
    items = []
    for key in sorted(ctx.corpus.timelines, key=_key_order):
        versions = ctx.corpus.timelines[key]
        for i, v in enumerate(versions):
            e, p = v.effective_from, v.promulgated
            if e is None:
                continue
            probes = []
            if e > p:   # promulgated before it takes effect
                o = p + timedelta(days=ctx.rng.randint(0, (e - p).days - 1)) if (e - p).days > 1 else p
                probes += [(e - DAY, o, "known_pending_before_effect"), (e, o, "known_pending_after_effect")]
            if i > 0:
                o = p - timedelta(days=ctx.rng.randint(1, 120))
                probes.append((e + timedelta(days=ctx.rng.randint(0, 60)), o, "unknown_future_amendment"))
            o = e + timedelta(days=ctx.rng.randint(1, 365))
            probes.append((e - timedelta(days=ctx.rng.randint(1, 365)), o, "retrospective"))
            for day, observed, kind in probes:
                g = ctx.gold("T2", key, day, observed)
                true = ctx.gold("T2-true", key, day)
                if g is None or true is None:
                    continue
                item = _base("T2", v.family, splits, len(items))
                item.update(article_key=key, article=ctx.label(key), file_kind=v.kind, date=_iso(day),
                            observed=_iso(observed), probe_type=kind, gold=g[1], gold_status=g[0],
                            gold_true=true[1], gold_true_status=true[0], differs_from_true=g[1] != true[1],
                            pivot_version=v.version_id, candidates=ctx.candidates(key))
                items.append(item)
    return items


# --------------------------------------------------------------------------- T3


def citations(text):
    """Article numbers of the parent 법률 cited as "법 제X조" in a 시행령 text."""
    out = set()
    for m in re.finditer(r"(?:^|[\s(「])법\s*제(\d+)조(?:의(\d+))?", text):
        out.add(f"제{int(m.group(1))}조" + (f"의{int(m.group(2))}" if m.group(2) else ""))
    return out


def law_decree_links(corpus):
    """{(law_key, decree_key)}: 시행령 articles whose some version cites 법 제X조."""
    links = set()
    for key, versions in corpus.timelines.items():
        family, rest = key.split("/", 1)
        kind = rest.split(":")[0]
        if kind != "시행령":
            continue
        for v in versions:
            for number in citations(v.text):
                law_key = f"{family}/법률:{number}"
                if law_key in corpus.timelines:
                    links.add((law_key, key))
    return links


def _change_days(versions):
    return [v.effective_from for v in versions if v.effective_from]


def _recent(versions, day, window):
    return any(day - window < e <= day for e in _change_days(versions))


def generate_t3(ctx, splits, window_days=365, keep_both=0.35):
    """Prefer dates where exactly one article of the pair changed within `window_days`."""
    items = []
    window = timedelta(days=window_days)
    tl = ctx.corpus.timelines
    for law_key, decree_key in sorted(law_decree_links(ctx.corpus)):
        law_number = law_key.split(":")[1]
        days = sorted(set(_change_days(tl[law_key]) + _change_days(tl[decree_key])))
        probes = set()
        for e in days:
            probes.add(e)
            probes.add(e + timedelta(days=ctx.rng.randint(1, 90)))
        for day in sorted(probes):
            gl, gd = ctx.gold("T3", law_key, day), ctx.gold("T3", decree_key, day)
            if gl is None or gd is None or gl[0] != "in_force" or gd[0] != "in_force":
                continue
            decree_version = next(v for v in tl[decree_key] if v.version_id == gd[1])
            if law_number not in citations(decree_version.text):
                ctx.excluded["T3:not_citing_at_date"] += 1
                continue
            rl, rd = _recent(tl[law_key], day, window), _recent(tl[decree_key], day, window)
            recent = "both" if rl and rd else "law" if rl else "decree" if rd else "none"
            if recent in ("both", "none") and ctx.rng.random() > keep_both:
                ctx.excluded["T3:downsampled_both_or_none_recent"] += 1
                continue
            family = law_key.split("/")[0]
            item = _base("T3", family, splits, len(items))
            item.update(article_keys=[law_key, decree_key], articles=[ctx.label(law_key), ctx.label(decree_key)],
                        date=_iso(day), gold=[gl[1], gd[1]], recent_change=recent,
                        candidates=[ctx.candidates(law_key), ctx.candidates(decree_key)])
            items.append(item)
    return items


# --------------------------------------------------------------------------- T4

T4_RULES = {
    "application": {
        "rule_basis": "행정기본법 제14조제2항 (당사자의 신청에 따른 처분은 처분 당시의 법령등에 따른다)",
        "events": ("신청일", "처분일"), "anchor": "처분일",
        "keywords": re.compile(r"신청"),
        "template": "{actor}은(는) {e1} {article}에 따른 처분을 신청하였고, 행정청은 {e2} 처분을 하였다. "
                    "법령에 특별한 규정이 없다고 할 때, 이 처분에 적용되는 {target}의 조문 판본은?",
    },
    "sanction": {
        "rule_basis": "행정기본법 제14조제3항 본문 (법령등 위반행위와 제재처분은 위반행위 당시의 법령등에 따른다); "
                      "같은 항 단서(위반행위 후 법령 변경으로 제재가 가벼워진 경우)는 결정적으로 판정할 수 없어 반영하지 않음",
        "events": ("위반행위일", "처분일"), "anchor": "위반행위일",
        "keywords": re.compile(r"위반|과태료|과징금|벌금|벌칙|취소|정지|제재"),
        "template": "{actor}은(는) {e1} {article}과 관련된 의무를 위반하였고, 행정청은 {e2} 제재처분을 하였다. "
                    "법령에 특별한 규정이 없다고 할 때, 위반행위의 성립과 제재처분에 적용되는 {target}의 조문 판본은?",
    },
    "completed_fact": {
        "rule_basis": "행정기본법 제14조제1항 (새로운 법령등은 효력 발생 전에 완성되거나 종결된 사실관계에는 적용되지 아니한다)",
        "events": ("사실관계완성일", "판단일"), "anchor": "사실관계완성일",
        "keywords": None,
        "template": "{actor}에 관한 {article} 관련 사실관계는 {e1}에 완성되었고, 행정청은 {e2}에 이를 판단하였다. "
                    "법령에 특별한 규정이 없다고 할 때, 이 사실관계에 적용되는 {target}의 조문 판본은?",
    },
}
ACTORS = ("갑", "을", "병", "주식회사 정", "무 법인")


def generate_t4(ctx, splits, control_rate=0.25):
    """Case templates; gold = versions at the anchor date chosen by 행정기본법 제14조."""
    items = []
    tl = ctx.corpus.timelines
    decree_of = defaultdict(list)
    for law_key, decree_key in law_decree_links(ctx.corpus):
        decree_of[law_key].append(decree_key)
    for key in sorted(tl, key=_key_order):
        versions = tl[key]
        if versions[0].kind != "법률":
            continue
        for i, v in enumerate(versions):
            e = v.effective_from
            if e is None or i == 0 or v.status != "in_force":
                continue
            for case, rule in T4_RULES.items():
                if rule["keywords"] and not rule["keywords"].search(v.text):
                    continue
                k1, k2 = ctx.rng.randint(1, 90), ctx.rng.randint(0, 90)
                d1, d2 = e - timedelta(days=k1), e + timedelta(days=k2)
                control = ctx.rng.random() < control_rate
                if control:      # both events after the change: the anchor choice does not matter
                    d1, d2 = e + timedelta(days=k2 // 2), e + timedelta(days=k2 + 1)
                anchor_day = d2 if rule["anchor"] == rule["events"][1] else d1
                other_day = d1 if anchor_day == d2 else d2
                keys = [key] + sorted(decree_of.get(key, []))[:1]
                gold, other = [], []
                for k in keys:
                    g, o = ctx.gold("T4", k, anchor_day), ctx.gold("T4", k, other_day)
                    if g is None or o is None:
                        break
                    gold.append(g)
                    other.append(o)
                if len(gold) != len(keys) or gold[0][0] != "in_force":
                    continue
                labels = [ctx.label(k) for k in keys]
                text = rule["template"].format(actor=ctx.rng.choice(ACTORS), e1=_fmt(d1), e2=_fmt(d2),
                                               article=labels[0], target=" 및 ".join(labels))
                item = _base("T4", v.family, splits, len(items))
                item.update(case_type=case, rule_basis=rule["rule_basis"], label_source="rule-derived",
                            text=text, events={rule["events"][0]: _iso(d1), rule["events"][1]: _iso(d2)},
                            anchor_event=rule["anchor"], anchor_date=_iso(anchor_day), article_keys=keys,
                            articles=labels, gold=[g[1] for g in gold], gold_status=[g[0] for g in gold],
                            non_anchor_versions=[o[1] for o in other],
                            anchor_matters=[g[1] for g in gold] != [o[1] for o in other],
                            control=control, candidates=[ctx.candidates(k) for k in keys])
                items.append(item)
    return items


# --------------------------------------------------------------------------- sampling and views


def subsample(items, size, rng):
    if size is None or len(items) <= size:
        return items
    keep = sorted(rng.sample(range(len(items)), size))
    return [items[i] for i in keep]


def by_split(items):
    out = {s: [] for s in SPLITS}
    for item in items:
        out[item["split"]].append(item)
    return out


def beir_view(corpus, tasks, ctx):
    """BEIR corpus/queries/qrels: one document per in-force article version."""
    docs, valid = [], set()
    for v in corpus.article_versions:
        if v.status != "in_force":
            continue
        valid.add(v.version_id)
        docs.append({"_id": v.version_id, "title": ctx.label(v.article_key),
                     "text": v.text, "metadata": {
                         "article_key": v.article_key, "family": v.family, "kind": v.kind, "number": v.number,
                         "promulgated": _iso(v.promulgated),
                         "effective_from": _iso(v.effective_from) if v.effective_from else None,
                         "effective_until": _iso(v.effective_until) if v.effective_until else None,
                         "ambiguous_effective": v.ambiguous_effective, "commit": v.commit}})
    queries, qrels = [], {s: [] for s in SPLITS}
    for item in tasks:
        golds = item["gold"] if isinstance(item["gold"], list) else [item["gold"]]
        if not golds or any(g not in valid for g in golds):
            continue
        keys = item.get("article_keys") or [item["article_key"]]
        negatives = [vid for k in keys for vid in ctx.candidates(k) if vid in valid and vid not in golds]
        queries.append({"_id": item["id"], "text": query_text(item), "metadata": {
            "task": item["task"], "split": item["split"], "family": item["family"],
            "date": item.get("date") or item.get("anchor_date"), "observed": item.get("observed"),
            "hard_negatives": negatives}})
        for g in golds:
            qrels[item["split"]].append((item["id"], g, 1))
    return docs, queries, qrels


def query_text(item):
    task = item["task"]
    if task == "T1":
        return f"{_fmt(date.fromisoformat(item['date']))} 기준으로 시행 중인 {item['article']}의 조문은?"
    if task == "T2":
        return (f"{_fmt(date.fromisoformat(item['observed']))}까지 공포된 법령만 알고 있을 때, "
                f"{_fmt(date.fromisoformat(item['date']))}에 시행 중일 {item['article']}의 조문은?")
    if task == "T3":
        return (f"{_fmt(date.fromisoformat(item['date']))} 기준으로 시행 중인 {item['articles'][0]}와 "
                f"이를 인용하는 {item['articles'][1]}의 조문은?")
    return item["text"]

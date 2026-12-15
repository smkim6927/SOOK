"""SOOK-Real/statute: a 2x2 "cutoff x late record" design from real Korean statute amendment histories.

  python scripts/build_real_statute.py [--source data/processed/kr_law] [--output data/processed/real/statute]

Source: the article versions built by scripts/build_kr_law.py from legalize-kr (read-only here).
A family is one article and one real amendment of it: v_old (the version in force before), v_new (the
version that replaced it, promulgated on P and effective on E, both known exactly) and a target date
d on which v_new is in force. Every record shown is a real version of that article with its real
promulgation date (the recording time), effective date and text (cut to 400 characters).

  C00  no cutoff, v_new removed  -> gold v_old
  C01  no cutoff, v_new present  -> gold v_new
  C10  cutoff K,  v_new removed  -> gold v_old
  C11  cutoff K,  v_new present  -> gold v_old if K < P (after_cutoff, answering v_new is a leak),
                                    gold v_new if K >= P

Half of the families (by hash of the family id) get K strictly between the previous promulgation and
P, the other half get P <= K < d. Nothing is judged by a model. The cell rule is checked against an
independent function (latest visible record whose effective date is on or before d); families that
fail any check are dropped and counted by reason, never repaired.
Pure standard library, deterministic.
"""
import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
TEXT_LIMIT = 400
OPEN_ENDED_DAYS = 30
MAX_PER_ARTICLE = 3
MAX_PER_LAW = 600
CELLS = ("C00", "C01", "C10", "C11")
BEFORE, AFTER = "before_promulgation", "after_promulgation"


def day(text):
    return date.fromisoformat(text)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def body(text):
    """Text without amendment markers (<개정 …>, [본조신설 …]) and whitespace: what the amendment changed."""
    return re.sub(r"\s+", "", re.sub(r"<[^<>]*>|\[[^\[\]]*\]", "", text))


def family_id_of(v_new):
    return "real-statute:" + v_new["version_id"]


def placement_of(family_id):
    """Deterministic half/half split of the cutoff placement."""
    return BEFORE if int(digest(family_id)[:8], 16) % 2 == 0 else AFTER


def independent_gold(records, target, cutoff=None):
    """Latest (by promulgation) visible record whose effective date is on or before the target date.

    Visible means promulgated on or before the cutoff when there is one. Returns the record id or None.
    Written without reference to v_old / v_new so it can check the cell rule.
    """
    best = None
    for record in records:
        if cutoff is not None and record["promulgated"] > cutoff:
            continue
        if record["effective"] > target:
            continue
        if best is None or record["promulgated"] >= best["promulgated"]:
            best = record
    return None if best is None else best["id"]


def build_family(versions, index, placement=None):
    """One family from the amendment that produced versions[index], or (None, drop reason).

    `versions` is every version of one article in promulgation order.
    """
    v_new = versions[index]
    if index == 0:
        return None, "no_previous_version"
    v_old = versions[index - 1]
    if v_new["status"] != "in_force":
        return None, "new_not_in_force"
    if v_new["ambiguous_effective"] or not v_new.get("effective_from"):
        return None, "new_effective_ambiguous"
    if v_old["status"] != "in_force":
        return None, "old_not_in_force"
    # the source also opens a version when only the title format or an amendment marker changed
    if v_old["text_hash"] == v_new["text_hash"] or body(v_old["text"]) == body(v_new["text"]):
        return None, "text_unchanged"
    P, E = day(v_new["promulgated"]), day(v_new["effective_from"])
    if sum(1 for v in versions if v["promulgated"] == v_new["promulgated"]) > 1:
        return None, "same_day_promulgation"
    earlier, later = versions[:index], versions[index + 1:]
    if any(v["ambiguous_effective"] or not v.get("effective_from") for v in earlier):
        return None, "earlier_record_effective_ambiguous"
    if any(v["status"] == "absent" or not v["text"] for v in earlier):
        return None, "earlier_record_without_text"
    if any(day(v["effective_from"]) >= E for v in earlier):
        return None, "out_of_order_effective"
    # v_new stays in force until the earliest possible effective date of any later version
    start = max(P, E)
    ends = [day(v["lo"]) for v in later if v.get("lo")]
    if any(not v.get("lo") for v in later):
        return None, "later_version_without_date"
    end = min(ends) if ends else None
    if end is not None:
        if end <= start:
            return None, "no_in_force_interval"
        target = start + (end - start) // 2
    else:
        target = start + timedelta(days=OPEN_ENDED_DAYS)
    family_id = family_id_of(v_new)
    placement = placement or placement_of(family_id)
    P_old = day(v_old["promulgated"])
    if placement == BEFORE:
        if (P - P_old).days < 2:
            return None, "no_room_before_promulgation"
        cutoff = P_old + (P - P_old) // 2
    else:
        cutoff = P + (E - P) // 2 if E > P else P
        if not cutoff < target:
            return None, "no_room_after_promulgation"
    # keep the design clean: v_new is the only version promulgated in (min(K, P), d]
    if any(min(cutoff, P) < day(v["promulgated"]) <= target for v in versions if v is not v_new):
        return None, "other_version_in_window"
    shown = [v for v in versions if day(v["promulgated"]) <= target]
    records = [{"id": f"v{n}", "version_id": v["version_id"], "promulgated": v["promulgated"],
                "effective": v["effective_from"], "text": v["text"][:TEXT_LIMIT]}
               for n, v in enumerate(shown, 1)]
    by_version = {r["version_id"]: r["id"] for r in records}
    title = (v_new.get("title") or "").strip().strip("()").strip()
    return {"family_id": family_id, "law": v_new["family"], "kind": v_new["kind"],
            "article_key": v_new["article_key"],
            "article": f"{v_new['family']} {v_new['kind']} {v_new['number']}" + (f"({title})" if title else ""),
            "shown_text_differs": body(v_old["text"][:TEXT_LIMIT]) != body(v_new["text"][:TEXT_LIMIT]),
            "target": target.isoformat(), "cutoff": cutoff.isoformat(), "placement": placement,
            "after_cutoff": cutoff < P, "records": records,
            "old_id": by_version[v_old["version_id"]], "new_id": by_version[v_new["version_id"]],
            "same_day_effect": P == E}, None


def render(article, records, target, cutoff):
    lines = [f"조문: {article}", "기록:"]
    lines += [f"{r['id']}: 공포 {r['promulgated']}, 시행 {r['effective']}: {r['text']}" for r in records]
    lines.append(f"{target}에 적용되는 판본은?")
    if cutoff:
        lines.append(f"{cutoff}까지 공포된 기록만 사용한다.")
    return "\n".join(lines)


def make_cases(family, split="x", n=0):
    """The four cells of a family, gold by the cell rule."""
    cases = []
    for cell in CELLS:
        with_cutoff, with_new = cell[1] == "1", cell[2] == "1"
        cutoff = family["cutoff"] if with_cutoff else None
        records = [dict(r) for r in family["records"] if with_new or r["id"] != family["new_id"]]
        after = bool(with_cutoff and with_new and family["after_cutoff"])
        gold = family["new_id"] if with_new and not after else family["old_id"]
        version_of = {r["id"]: r["version_id"] for r in records}
        late = [r["id"] for r in records if cutoff and r["promulgated"] > cutoff]
        ignoring = independent_gold(records, family["target"])
        cases.append({
            "case_id": f"real-statute-{split}-{n}-{cell}", "family_id": family["family_id"], "variant": cell,
            "law": family["law"], "kind": family["kind"], "article": family["article"],
            "article_key": family["article_key"], "target": family["target"], "cutoff": cutoff,
            "cutoff_placement": family["placement"], "after_cutoff": after,
            "shown_text_differs": family["shown_text_differs"], "records": records,
            "late_records": late, "gold": gold, "gold_version_id": version_of.get(gold),
            "leak_answer": ignoring if ignoring != gold else None,
            "text": render(family["article"], records, family["target"], cutoff),
            "answer": json.dumps({"version": gold}, ensure_ascii=False)})
    return cases


def gold_agrees(cases):
    return all(independent_gold(c["records"], c["target"], c["cutoff"]) == c["gold"] for c in cases)


def load_versions(path):
    by_article = defaultdict(list)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            by_article[row["article_key"]].append(row)
    for rows in by_article.values():
        rows.sort(key=lambda r: r["promulgated"])  # stable: keeps source order within a day
    return by_article


def build(source):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    split_of = {law: split for split, laws in manifest["splits"].items() for law in laws}
    by_article = load_versions(source / "corpus" / "article_versions.jsonl")
    drops, families, amendments = Counter(), [], 0
    for key in sorted(by_article):
        versions = by_article[key]
        for index in range(len(versions)):
            amendments += 1
            family, reason = build_family(versions, index)
            if family is None:
                drops[reason] += 1
            elif not gold_agrees(make_cases(family)):
                drops["gold_check_disagrees"] += 1
            else:
                families.append(family)
    eligible = len(families)
    # caps: at most 3 families per article, 600 per law, chosen by hash of the family id
    per_article, per_law, kept = Counter(), Counter(), []
    for family in sorted(families, key=lambda f: digest(f["family_id"])):
        if per_article[family["article_key"]] >= MAX_PER_ARTICLE:
            drops["cap_per_article"] += 1
        elif per_law[family["law"]] >= MAX_PER_LAW:
            drops["cap_per_law"] += 1
        else:
            per_article[family["article_key"]] += 1
            per_law[family["law"]] += 1
            kept.append(family)
    kept.sort(key=lambda f: (f["law"], f["article_key"], f["target"], f["family_id"]))
    out = {split: [] for split in manifest["splits"]}
    stats = {split: Counter() for split in out}
    laws = {split: Counter() for split in out}
    for family in kept:
        split = split_of[family["law"]]
        stats[split]["families"] += 1
        stats[split]["after_cutoff_families"] += family["after_cutoff"]
        stats[split]["same_day_effect_families"] += family["same_day_effect"]
        stats[split]["shown_text_identical_families"] += not family["shown_text_differs"]
        laws[split][family["law"]] += 1
        out[split].extend(make_cases(family, split, stats[split]["families"]))
    return manifest, out, stats, laws, drops, amendments, eligible


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", type=Path, default=ROOT / "data/processed/kr_law")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/real/statute")
    args = parser.parse_args()
    manifest, out, stats, laws, drops, amendments, eligible = build(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for split, cases in out.items():
        payload = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)
        (args.output / f"{split}.jsonl").write_text(payload, encoding="utf-8")
        hashes[f"{split}.jsonl"] = digest(payload)
    summary = {
        "name": "SOOK-Real/statute",
        "source": dict(manifest["source"], built_from="data/processed/kr_law/corpus/article_versions.jsonl"),
        "design": {"cells": list(CELLS), "text_limit": TEXT_LIMIT, "open_ended_days": OPEN_ENDED_DAYS,
                   "max_families_per_article": MAX_PER_ARTICLE, "max_families_per_law": MAX_PER_LAW},
        "candidate_amendments": amendments, "eligible_families_before_caps": eligible,
        "splits": {split: {"families": s["families"], "cases": len(out[split]),
                           "after_cutoff_families": s["after_cutoff_families"],
                           "after_cutoff_share": round(s["after_cutoff_families"] / max(1, s["families"]), 4),
                           "same_day_effect_share": round(s["same_day_effect_families"] / max(1, s["families"]), 4),
                           "shown_text_identical_families": s["shown_text_identical_families"],
                           "families_per_law": dict(sorted(laws[split].items()))}
                   for split, s in stats.items()},
        "drops": dict(sorted(drops.items())),
        "files_sha256": hashes,
    }
    (args.output / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

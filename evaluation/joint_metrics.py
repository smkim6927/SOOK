"""Exact, deterministic metrics for SOOK-JTD predictions (no judge model, no human rating).

A prediction is {"anchors": {rule: date | "insufficient"}, "versions": {rule: version id |
"insufficient"}, "decisions": {id: {"label", "amount"}}, "propagation": {correction: [output ids]},
"evidence": [ids], "confidence": float in [0, 1]}. A missing field counts as wrong.

  version_accuracy   per-rule version accuracy, micro over rules
  jva                Joint Version Accuracy: exact match of the whole version vector against any
                     acceptable vector (an exact-match measure, not partial credit)
  decision_accuracy  every decision's label and amount equal
  joint              JVA and decision accuracy together (joint exact match)
  HDA(k)             `by_factor(rows, "order")`: joint exact match by interaction order k; the
                     same helper groups by any factor or by level
  TCC                `consistency`: a contrast-set consistency measure; a counterfactual pair
                     counts only if the original and the edited case are both joint-exact,
                     reported over pairs whose outputs must change and pairs where all must stay
  TCVR               share of checkable hard constraints the prediction violates (also by type);
                     a constraint is checkable when the versions it reads are predicted and not
                     "insufficient", so abstaining never violates and TCVR must be read with accuracy
  propagation        micro precision/recall/F1 over (case, correction, output id), plus the share
                     of corrections whose set is exactly right (empty sets included)
  evidence           micro precision/recall/F1 over (case, cited id)

Calibration metrics are in evaluation/calibration_metrics.py; `cluster_bootstrap` gives seeded
percentile intervals with families (or cases) as the resampled unit, as in evaluation/compare.py.
"""
from collections import defaultdict
from random import Random
from statistics import quantiles

from benchmarks.joint_dependency.resolver import INSUFFICIENT, decision_for
from evaluation import calibration_metrics as cal


def _ratio(hits, n):
    return {"hits": hits, "n": n, "rate": hits / n if n else None}


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def violations(case, pred):
    """[(constraint type, violated)] for every checkable constraint of the case."""
    versions, out = pred.get("versions") or {}, []
    for c in case["gold"]["constraints"]:
        if c["type"] == "decision":
            if any(versions.get(r) is None for r in case["gold"]["versions"]):
                continue
            implied = decision_for(case["input"], case["gold"]["known_at"], versions)
            if implied is None:
                continue
            got = (pred.get("decisions") or {}).get(c["decision"]) or {}
            want = implied[c["decision"]]
            out.append(("decision", (got.get("label"), got.get("amount")) != (want["label"], want["amount"])))
        elif c["type"] == "dependency":
            on, mine = versions.get(c["on"]), versions.get(c["rule"])
            if mine in (None, INSUFFICIENT) or on not in c["table"]:
                continue
            out.append(("dependency", mine != c["table"][on]))
        else:
            mine = versions.get(c["rule"])
            if mine in (None, INSUFFICIENT):
                continue
            out.append((c["type"], mine not in c["allowed"]))
    return out


def score(case, pred):
    """One row of per-case results."""
    gold, pred = case["gold"], pred or {}
    versions, anchors = pred.get("versions") or {}, pred.get("anchors") or {}
    rules = list(gold["versions"])
    rule_hits = sum(versions.get(r) == gold["versions"][r] for r in rules)
    jva = any(all(versions.get(r) == vec[r] for r in rules) for vec in gold["acceptable_versions"])
    decided = pred.get("decisions") or {}
    decision = all((decided.get(d) or {}).get("label") == v["label"] and (decided.get(d) or {}).get("amount") == v["amount"]
                   for d, v in gold["decisions"].items())
    tp = fp = fn = exact = 0
    spread = pred.get("propagation") or {}
    for c, want in gold["propagation"].items():
        got, want = set(spread.get(c) or ()), set(want)
        tp, fp, fn, exact = tp + len(got & want), fp + len(got - want), fn + len(want - got), exact + (got == want)
    cited, needed = set(pred.get("evidence") or ()), set(gold["evidence"])
    broken = defaultdict(lambda: [0, 0])
    for kind, bad in violations(case, pred):
        broken[kind][0] += bad
        broken[kind][1] += 1
    return {"case_id": case["case_id"], "family_id": case["family_id"], "split": case["split"], "level": case["level"],
            "variant": case["variant"], "contrast": case["contrast"], "edit": case["edit"], "factors": case["factors"],
            "rules": len(rules), "rule_hits": rule_hits,
            "anchor_hits": sum(anchors.get(r) == gold["anchors"][r] for r in rules),
            "jva": jva, "decision": decision, "joint": jva and decision,
            "prop": (tp, fp, fn), "prop_exact": exact, "prop_sets": len(gold["propagation"]),
            "evidence": (len(cited & needed), len(cited - needed), len(needed - cited)),
            "constraints": dict(broken), "confidence": pred.get("confidence")}


def score_all(cases, predictions):
    """Rows for every case; `predictions` maps case id to prediction (missing: all wrong)."""
    return [score(c, predictions.get(c["case_id"])) for c in cases]


def consistency(rows):
    """TCC over counterfactual pairs: both members joint-exact."""
    by_id = {r["case_id"]: r for r in rows}
    change, stay = [], []
    for r in rows:
        if r["variant"] == "counterfactual" and r["contrast"] in by_id:
            (change if r["edit"]["must_change"] else stay).append(r["joint"] and by_id[r["contrast"]]["joint"])
    return {"tcc": _ratio(sum(change + stay), len(change + stay)), "tcc_change": _ratio(sum(change), len(change)),
            "tcc_no_change": _ratio(sum(stay), len(stay))}


def summarize(rows, bins=10):
    n = len(rows)
    out = {"cases": n,
           "version_accuracy": _ratio(sum(r["rule_hits"] for r in rows), sum(r["rules"] for r in rows)),
           "anchor_accuracy": _ratio(sum(r["anchor_hits"] for r in rows), sum(r["rules"] for r in rows)),
           "jva": _ratio(sum(r["jva"] for r in rows), n), "decision_accuracy": _ratio(sum(r["decision"] for r in rows), n),
           "joint": _ratio(sum(r["joint"] for r in rows), n),
           "propagation": _prf(*(sum(r["prop"][i] for r in rows) for i in range(3))),
           "propagation_exact": _ratio(sum(r["prop_exact"] for r in rows), sum(r["prop_sets"] for r in rows)),
           "evidence": _prf(*(sum(r["evidence"][i] for r in rows) for i in range(3))),
           **consistency(rows)}
    kinds = sorted({k for r in rows for k in r["constraints"]})
    total = [sum(r["constraints"].get(k, [0, 0])[i] for r in rows for k in kinds) for i in (0, 1)]
    out["tcvr"] = _ratio(*total)
    out["tcvr_by_type"] = {k: _ratio(sum(r["constraints"].get(k, [0, 0])[0] for r in rows),
                                     sum(r["constraints"].get(k, [0, 0])[1] for r in rows)) for k in kinds}
    confident = [r for r in rows if r["confidence"] is not None]
    if confident:
        conf, ok = [r["confidence"] for r in confident], [r["joint"] for r in confident]
        out["calibration"] = {"n": len(confident), "brier": cal.brier(conf, ok), "ece": cal.ece(conf, ok, bins),
                              "ece_bins": bins, "aurc": cal.aurc(conf, ok)}
    return out


def by_factor(rows, factor, field="joint"):
    """{value: rate of `field`} grouping rows by a factor (e.g. "order" gives HDA(k)), by "level", or
    by a function of the row (rows it maps to None are left out)."""
    groups = defaultdict(list)
    for r in rows:
        value = factor(r) if callable(factor) else r["level"] if factor == "level" else r["factors"][factor]
        if value is not None:
            groups[value].append(r[field])
    return {v: _ratio(sum(g), len(g)) for v, g in sorted(groups.items(), key=lambda x: str(x[0]))}


def cluster_bootstrap(rows, statistic, *, unit="family_id", draws=1000, seed=911):
    """Seeded 95% percentile interval of `statistic(rows)` resampling whole units (families by default);
    None when the statistic is undefined on almost every resample."""
    clusters = defaultdict(list)
    for r in rows:
        clusters[r[unit]].append(r)
    keys = sorted(clusters)
    rng = Random(seed)
    values = []
    for _ in range(draws):
        sample = [row for k in rng.choices(keys, k=len(keys)) for row in clusters[k]]
        value = statistic(sample)
        if value is not None:
            values.append(value)
    if len(values) < 2:  # the statistic is undefined on (almost) every resample, e.g. no family of that kind
        return None
    cuts = quantiles(values, n=40, method="inclusive")
    return cuts[0], cuts[-1]

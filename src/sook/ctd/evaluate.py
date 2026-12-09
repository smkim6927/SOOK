"""Evaluation of a CTD reasoner on SOOK-JTD splits, and paired comparison of two runs.

  python -m sook.ctd.evaluate run RUN [--track nl_extracted --transcriptions LLM_RUN] [--splits ...]
  python -m sook.ctd.evaluate compare RUN_A RUN_B [--splits ...] [--metric joint]

`run` evaluates a trained run (best checkpoint, its fitted calibrators) on either track and writes
RUN/eval-<track>/<split>/; a reasoner trained on the structured track is thereby also scored on the
structure an LLM transcribed from the text (nl_extracted), which is reported as that track. With
--transcriptions, either track is scored on exactly the cases the LLM run attempted (a case whose
reply could not be used counts as wrong on nl_extracted), so the two tracks compare one to one.

Reported per split (metrics.json), never mixing tracks or calling a hybrid method neural:
  inputs        cases and invalid inputs (no usable observable record, e.g. an unusable transcription);
                an invalid input predicts nothing and counts as wrong in every rate
  neural        version accuracy, joint version accuracy (JVA), D1 / D2 label accuracy of the
                decision head (labels only: the head predicts no amounts)
  hybrid        joint_metrics.summarize with decisions executed from the predicted versions
                (reasoner.hybrid): joint exact match, decision accuracy, evidence F1, TCC (change /
                no change), TCVR; propagation is not predicted and scores 0
  candidates    candidate recall (gold version in the candidate pool) and accuracy on the rules whose
                pool contains the gold version (oracle-candidate view; equal to the above at recall 1)
  extended      complete evidence recall, constraint coverage (no hard constraint violated),
                confidence coverage, joint accuracy of label-changing and label-preserving twins
  groups        joint exact match by level, arity k, depth, compound status, compound operator
  interval      95% cluster-bootstrap interval of joint exact match over families
  dependence    observed JVA against independent-error references: per case the product over its
                rules of the accuracy of rules in the same stratum (case level x the rule's
                dependency level) on this split, and the same over dependency components (rules
                linked by exemption references share evidence and are counted as one unit, with the
                accuracy of components of the same level and size); observed - reference > 0 means
                errors co-occur more than independence predicts
  calibration   per confidence method (raw, temperature, logistic, latent): calibration.report
                against hybrid joint exact match (kept as before)
  calibration_targets  the same reports per target, each scored against its own correctness:
                version (all versions right, jva), decision (decisions right), hybrid (both); raw
                and temperature are version confidences, logistic and latent are fitted per target
                on the calibration split. OOD ECE is the main calibration number (report.py).
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from evaluation.compare import bootstrap_interval, holm, sign_flip_p
from evaluation.joint_metrics import by_factor, cluster_bootstrap, score_all, summarize
from sook.ctd import calibration as calib
from sook.ctd.data import D1_LABELS, D2_LABELS, INSUFFICIENT
from sook.ctd.model import collate
from sook.ctd.reasoner import decode, hybrid


@torch.no_grad()
def predict(model, examples, cache, batch_size=16, device="cpu"):
    model.eval()
    preds = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        batch = collate(chunk, cache).to(device)
        preds += decode(batch, model(batch))
    return preds


TARGETS = {"version": "jva", "decision": "decision", "hybrid": "joint"}  # target -> per-case row flag


def _fitted(method, target):
    """Calibrator key of a fitted method for a target ("logistic", "latent": hybrid, as before)."""
    return method if target == "hybrid" else f"{method}:{target}"


def confidences(preds, calibrators):
    """{method: [confidence per case]} for the fitted calibrators (raw and temperature: the product of
    the version probabilities; logistic and latent: fitted to one target each, see TARGETS)."""
    feats = calib.features([p["logits"] for p in preds])
    out = {"raw": feats[:, 0].exp().tolist()}
    if "temperature" in calibrators:
        t = calibrators["temperature"]
        out["temperature"] = calib.features([p["logits"] / t for p in preds])[:, 0].exp().tolist()
    latent = torch.stack([p["case_vector"] for p in preds]) if preds else torch.zeros(0, 1)
    for key, model in calibrators.items():
        if key.split(":")[0] == "logistic":
            out[key] = torch.sigmoid(model(feats)).tolist()
        elif key.split(":")[0] == "latent":
            out[key] = torch.sigmoid(model(latent, feats)).detach().tolist()
    return out


def calibration_by_target(conf, rows, bins):
    """{target: {method: report}}: each target scored with the version confidences (raw, temperature)
    and the methods fitted to that target."""
    out = {}
    for target, flag in TARGETS.items():
        correct = [r[flag] for r in rows]
        methods = {m: m for m in ("raw", "temperature")} | {m: _fitted(m, target) for m in ("logistic", "latent")}
        out[target] = {m: calib.report(conf[key], correct, bins) for m, key in methods.items() if key in conf}
    return out


def fit_calibrators(preds, cases):
    """Calibrators fitted on calibration-split predictions of a frozen reasoner (after `evaluate` on
    that split, so each prediction carries its scored row)."""
    gold = {c["case_id"]: c["gold"] for c in cases}
    rows = []
    for p in preds:
        accepted = gold[p["case_id"]]["acceptable_versions"]
        for i, rid in enumerate(p["versions"]):
            pool = p["candidates"][rid]
            target = next((k for k, v in enumerate(pool) if any(vec[rid] == v for vec in accepted)), None)
            if target is not None:
                rows.append((p["logits"][i][:len(pool)], target))
    out = {}
    if rows:
        width = max(len(lg) for lg, _ in rows)
        stacked = torch.stack([torch.nn.functional.pad(lg, (0, width - len(lg)), value=float("-inf")) for lg, _ in rows])
        out["temperature"] = calib.fit_temperature(stacked, torch.tensor([t for _, t in rows]))
    feats = calib.features([p["logits"] for p in preds])
    for target, flag in TARGETS.items():
        correct = torch.tensor([float(p["_row"][flag]) for p in preds])
        if len(set(correct.tolist())) == 2:  # both outcomes needed to fit a correctness model
            out[_fitted("logistic", target)] = calib.Logistic().fit(feats, correct)
            latent = torch.stack([p["case_vector"] for p in preds])
            out[_fitted("latent", target)] = calib.LatentHead(latent.shape[-1]).fit(latent, feats, correct)
    return out


def evaluate(model, cases, examples, cache, calibrators=None, *, batch_size=16, device="cpu", bins=10, sources=None):
    """(rows, metrics, preds) for one split. `sources`: case id -> the observable record the hybrid
    step executes on (default: the case's structured view; the NL track passes transcriptions)."""
    preds = predict(model, examples, cache, batch_size, device)
    by_id = {c["case_id"]: c for c in cases}
    for ex, p in zip(examples, preds):
        p["candidates"] = {rid: [c.version for c in ex.observed.groups[rid]] for rid in ex.observed.rules}
        p["structure"] = {"level": dict(ex.observed.level), "refs": dict(ex.observed.refs)}
    answers = {}
    for p in preds:
        case = by_id[p["case_id"]]
        source = (sources or {}).get(p["case_id"], case["input"] if sources is None else None)
        anchors, decisions = hybrid(source, p["versions"]) if source is not None else ({}, {})
        answers[p["case_id"]] = {"versions": p["versions"], "anchors": anchors, "decisions": decisions,
                                 "evidence": p["evidence"], "propagation": {}, "confidence": None}
    rows = score_all(cases, answers)
    for p, row in zip(preds, rows):
        p["_row"] = row
    conf = confidences(preds, calibrators or {})
    for row, c in zip(rows, conf.get("raw", [])):
        row["confidence"] = c
    invalid = sum(not ex.valid for ex in examples)
    # an invalid input (no usable record) predicts nothing and is scored as wrong in every rate below
    metrics = {"cases": len(rows), "inputs": {"cases": len(examples), "invalid": invalid},
               "hybrid": summarize(rows, bins)}
    metrics["neural"] = neural_metrics(preds, by_id, rows)
    metrics["candidates"] = candidate_metrics(preds, by_id)
    metrics["extended"] = extended_metrics(rows, answers, by_id)
    status = lambda r: r["factors"].get("compound") and f"k{r['factors']['order']} {r['factors']['compound']}"  # noqa: E731
    op = lambda r: r["factors"].get("compound_op")  # noqa: E731
    metrics["groups"] = {"level": by_factor(rows, "level"), "order": by_factor(rows, "order"),
                         "depth": by_factor(rows, "depth"), "compound": by_factor(rows, status),
                         "operator": by_factor(rows, op)}
    if rows:
        lo, hi = cluster_bootstrap(rows, lambda rs: sum(r["joint"] for r in rs) / len(rs) if rs else None)
        metrics["interval"] = {"joint_ci95": [lo, hi], "unit": "family_id"}
    metrics["dependence"] = dependence(preds, by_id)
    correct = [r["joint"] for r in rows]
    metrics["calibration"] = {m: calib.report(c, correct, bins) for m, c in conf.items() if ":" not in m}
    metrics["calibration_targets"] = calibration_by_target(conf, rows, bins)
    for p in preds:
        p["answer"] = answers[p["case_id"]]
    for m, cs in conf.items():
        for p, c in zip(preds, cs):
            p.setdefault("confidences", {})[m] = c
    return rows, metrics, preds


def dependence(preds, by_id):
    """Observed joint version accuracy vs independence references (see module doc)."""
    rules, components = [], []
    for p in preds:
        case = by_id[p["case_id"]]
        ok = {rid: any(p["versions"].get(rid) == vec[rid] for vec in case["gold"]["acceptable_versions"])
              for rid in case["gold"]["versions"]}
        level = p["structure"]["level"]
        parent = {rid: rid for rid in ok}

        def root(x):
            while parent[x] != x:
                x = parent[x]
            return x
        for rid, refs in p["structure"]["refs"].items():
            for other in refs:
                if other in parent and rid in parent:
                    parent[root(rid)] = root(other)
        groups = defaultdict(list)
        for rid in ok:
            groups[root(rid)].append(rid)
        rules.append([((case["level"], level.get(rid, 0)), ok[rid]) for rid in ok])
        components.append([((case["level"], len(g)), all(ok[r] for r in g)) for g in groups.values()])

    def reference(per_case):
        totals = defaultdict(lambda: [0, 0])
        for units in per_case:
            for stratum, good in units:
                totals[stratum][0] += good
                totals[stratum][1] += 1
        acc = {k: a / n for k, (a, n) in totals.items()}
        refs = []
        for units in per_case:
            value = 1.0
            for stratum, _ in units:
                value *= acc[stratum]
            refs.append(value)
        return sum(refs) / max(1, len(refs))
    observed = sum(all(good for _, good in units) for units in rules) / max(1, len(rules))
    ind, comp = reference(rules), reference(components)
    return {"jva": observed, "independent_reference": ind, "component_reference": comp,
            "excess_over_independent": observed - ind, "excess_over_component": observed - comp}


def neural_metrics(preds, by_id, rows):
    d1 = [(p["neural_decisions"]["D1"], by_id[p["case_id"]]["gold"]["decisions"]["D1"]["label"]) for p in preds]
    d2 = [(p["neural_decisions"]["D2"], by_id[p["case_id"]]["gold"]["decisions"]["D2"]["label"]) for p in preds
          if "D2" in by_id[p["case_id"]]["gold"]["decisions"]]
    n = len(rows)
    return {"version_accuracy": sum(r["rule_hits"] for r in rows) / max(1, sum(r["rules"] for r in rows)),
            "jva": sum(r["jva"] for r in rows) / max(1, n),
            "d1_label_accuracy": sum(a == b for a, b in d1) / max(1, len(d1)),
            "d2_label_accuracy": sum(a == b for a, b in d2) / max(1, len(d2)) if d2 else None,
            "labels": {"d1": list(D1_LABELS), "d2": list(D2_LABELS)}}


def candidate_metrics(preds, by_id):
    hit = total = right = in_pool = 0
    for p in preds:
        gold = by_id[p["case_id"]]["gold"]
        for rid, want in gold["versions"].items():
            total += 1
            pool = p["candidates"].get(rid, [])
            ok = any(vec[rid] in pool for vec in gold["acceptable_versions"])
            hit += ok
            if ok:
                in_pool += 1
                right += any(p["versions"].get(rid) == vec[rid] for vec in gold["acceptable_versions"])
    return {"recall": hit / max(1, total), "rules": total,
            "oracle_candidate_version_accuracy": right / max(1, in_pool)}


def extended_metrics(rows, answers, by_id):
    complete = [set(by_id[r["case_id"]]["gold"]["evidence"]) <= set(answers[r["case_id"]]["evidence"]) for r in rows]
    clean = [all(bad == 0 for bad, _ in r["constraints"].values()) for r in rows]
    twins = defaultdict(list)
    for r in rows:
        if r["variant"] == "counterfactual":
            twins["label_changing" if r["edit"]["must_change"] else "label_preserving"].append(r["joint"])
    n = max(1, len(rows))
    return {"complete_evidence_recall": sum(complete) / n, "constraint_coverage": sum(clean) / n,
            "confidence_coverage": sum(r["confidence"] is not None for r in rows) / n,
            **{f"{k}_joint": sum(v) / len(v) for k, v in twins.items() if v},
            **{f"{k}_cases": len(v) for k, v in twins.items()}}


def write(folder, rows, metrics, preds):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n", encoding="utf-8")
    with (folder / "predictions.jsonl").open("w", encoding="utf-8") as out:
        for p, row in zip(preds, rows):
            out.write(json.dumps({"case_id": p["case_id"], "family_id": row["family_id"], "answer": p["answer"],
                                  "neural_decisions": p["neural_decisions"], "probs": p["probs"],
                                  "candidates": p["candidates"], "confidences": p.get("confidences", {}),
                                  "joint": row["joint"], "jva": row["jva"]}, default=str) + "\n")


def family_scores(path, metric="joint"):
    scores = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        scores[row["family_id"]].append(float(row[metric]))
    return {f: sum(v) / len(v) for f, v in scores.items()}


def compare(run_a, run_b, splits, metric="joint"):
    """Paired family-level comparison per split: mean difference, 95% bootstrap interval, sign-flip p,
    Holm-adjusted across splits."""
    results = {}
    for split in splits:
        a = family_scores(Path(run_a) / "eval" / split / "predictions.jsonl", metric)
        b = family_scores(Path(run_b) / "eval" / split / "predictions.jsonl", metric)
        shared = sorted(set(a) & set(b))
        diffs = [a[f] - b[f] for f in shared]
        results[split] = {"families": len(shared), "a": sum(a[f] for f in shared) / max(1, len(shared)),
                          "b": sum(b[f] for f in shared) / max(1, len(shared)),
                          "delta": sum(diffs) / max(1, len(diffs)),
                          "ci95": bootstrap_interval(diffs) if diffs else None,
                          "p": sign_flip_p(diffs) if diffs else None}
    ps = {s: r["p"] for s, r in results.items() if r["p"] is not None}
    for s, adj in zip(ps, holm(list(ps.values()))):
        results[s]["p_holm"] = adj
    return results


def check_run(run, encoder):
    """Refuse to evaluate or probe a trained run with another featurisation or encoder revision than it
    was trained with (runs from before data.FEATURES existed used ctd-features-v1)."""
    from sook.ctd.data import FEATURES
    provenance = json.loads((Path(run) / "provenance.json").read_text(encoding="utf-8"))
    trained = provenance.get("features", "ctd-features-v1")
    if trained != FEATURES:
        raise RuntimeError(f"{run} was trained on features {trained}, this code makes {FEATURES}: train a new run")
    if encoder.revision != provenance.get("encoder_revision"):
        raise RuntimeError(f"{run} was trained with encoder revision {provenance.get('encoder_revision')}, "
                           f"not {encoder.revision}")


def evaluate_run(run, track="structured", transcriptions="", splits=None, recalibrate=False):
    """Evaluate a trained run on a track; returns {split: metrics}. `recalibrate` fits the calibrators
    again on the run's calibration split (calibration-targets.pt; calibration.pt is kept as it is), so
    a run trained before per-target calibrators gets them without retraining."""
    from sook.ctd.config import Config
    from sook.ctd.data import load_examples, read_transcriptions
    from sook.ctd.encoder import EmbeddingCache, build_encoder
    from sook.ctd.model import CTDModel
    run = Path(run)
    config = Config.load(run / "config.json")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = build_encoder(config)
    check_run(run, encoder)
    cache = EmbeddingCache(encoder, config.cache)
    model = CTDModel(encoder.dim, config).to(device)
    model.load_state_dict(torch.load(run / "checkpoints" / "best.pt", weights_only=False)["model"])
    calibrators = torch.load(run / "calibration.pt", weights_only=False) if (run / "calibration.pt").exists() else {}
    read = lambda split: [json.loads(line) for line in  # noqa: E731
                          (Path(config.data) / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
                          if line.strip()][:config.limit or None]
    if recalibrate:
        cases = read(config.calibration_split)
        examples = load_examples(cases, visibility=config.visibility, lang=config.lang)
        _, _, preds = evaluate(model, cases, examples, cache, {}, batch_size=config.batch_size, device=device,
                               bins=config.calibration_bins)
        calibrators = fit_calibrators(preds, cases)
        tmp = run / "calibration-targets.tmp"
        torch.save(calibrators, tmp)
        tmp.replace(run / "calibration-targets.pt")
    out = {}
    for split in splits or config.test_splits:
        cases = read(split)
        attempted = read_transcriptions(transcriptions, split) if transcriptions else None
        if attempted is not None:  # both tracks on the cases the LLM was run on, so they compare
            cases = [c for c in cases if c["case_id"] in attempted]
        found = attempted if track == "nl_extracted" else None
        examples = load_examples(cases, visibility=config.visibility, lang=config.lang, transcriptions=found)
        rows, metrics, preds = evaluate(model, cases, examples, cache, calibrators, batch_size=config.batch_size,
                                        device=device, bins=config.calibration_bins, sources=found)
        metrics.update(split=split, track=track, transcriptions=transcriptions or None,
                       transcribed_cases=None if found is None else len(found))
        write(run / f"eval-{track}" / split, rows, metrics, preds)
        cache.save()
        out[split] = metrics
        print(f"{track}/{split}: joint {metrics['hybrid']['joint']['rate']:.3f}, JVA {metrics['neural']['jva']:.3f}, "
              f"invalid inputs {metrics['inputs']['invalid']}/{metrics['inputs']['cases']}", flush=True)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("run")
    r.add_argument("--track", choices=("structured", "nl_extracted"), default="structured")
    r.add_argument("--recalibrate", action="store_true",
                   help="fit the per-target calibrators again on the calibration split (calibration-targets.pt)")
    r.add_argument("--transcriptions", default="", help="evaluation/jtd_llm.py run folder (extract mode)")
    r.add_argument("--splits", nargs="+")
    c = sub.add_parser("compare")
    c.add_argument("run_a")
    c.add_argument("run_b")
    c.add_argument("--splits", nargs="+", default=["test_iid", "test_ood_ops", "test_ood_depth", "test_ood_roles",
                                                    "test_ood_time", "test_ood_arity"])
    c.add_argument("--metric", default="joint", choices=("joint", "jva"))
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.track == "nl_extracted" and not args.transcriptions:
            parser.error("--track nl_extracted needs --transcriptions")
        evaluate_run(args.run, args.track, args.transcriptions, args.splits, args.recalibrate)
        return
    print(json.dumps(compare(args.run_a, args.run_b, args.splits, args.metric), indent=2))


if __name__ == "__main__":
    main()

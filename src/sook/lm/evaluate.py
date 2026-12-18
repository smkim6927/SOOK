"""Evaluate a trained adapter (or the base model) on SOOK-JTD with the training prompt; tabulate runs.

  python -m sook.lm.evaluate --adapter RUNS/sir-s777/adapter --output EVAL/sir-s777 [--splits ...] [--limit N]
  python -m sook.lm.evaluate --output EVAL/base-8b                      # the base model, same prompt
  python -m sook.lm.evaluate --report EVAL/*                            # markdown table
  python -m sook.lm.evaluate --rescore EVAL/*                           # re-score from cached replies (no GPU)

Decoding follows the training condition (`infer` in the run's config.json; --mode overrides): answer;
confidence (the draft also scores its per-output confidence: ECE, Brier, AURC); repair (every output of the
draft re-checked once); selective (outputs with confidence below --tau re-checked once; CFR, docs/38).
Repairs are cached in <split>/repairs.jsonl like replies.

Greedy decoding (vLLM with the LoRA adapter, or transformers). Per split (data/processed/lm/<split>.jsonl):

  joint      every queried rule version and outcome right (field: share of outputs right)
  pairs      over the split's pairs of worlds: TCC (both worlds joint-right), revise (outputs that must
             change, right in both worlds), preserve (outputs that must stay, right in both worlds), PIR
             (pivotal pairs whose prediction does not change on the outputs that must), NSR (null pairs
             whose prediction changes anywhere)
  factorial  f-* splits: error per cell, interaction, revise/preserve, leakage (evaluation/factorial.py)
  impact     when the reply has "impact": exact match of each impact set
Writes <output>/<split>/{replies,predictions}.jsonl and metrics.json, and <output>/summary.json.
"""
import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import re

from evaluation import factorial as F
from evaluation.jtd_llm import answer, last_json
from sook.lm import cfr as C
from sook.lm.cfr import outputs_of
from sook.lm.real import real_split
from sook.tracking import progress

SPLITS = ("v2-test_iid", "v2-test_ood_ops", "v2-test_ood_depth", "v2-test_ood_roles", "v2-test_ood_time",
          "v2-test_ood_arity", "f-test", "f-test_ood_depth", "f-test_ood_ops", "f-test_ood_roles", "f-test_ood_time",
          "f-test_ood_arity")


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def score_split(examples, pairs, preds):
    """Metrics of one split from {example id: parsed reply object or None}."""
    got = {e["id"]: outputs_of(preds.get(e["id"])) for e in examples}
    right = {e["id"]: {f: got[e["id"]].get(f) == e["gold"][f] for f in e["gold"]} for e in examples}
    joint = {i: all(r.values()) for i, r in right.items()}
    res = {"n": len(examples), "joint": sum(joint.values()) / len(joint),
           "field": sum(sum(r.values()) for r in right.values()) / sum(len(r) for r in right.values()),
           "unparsed": sum(preds.get(e["id"]) is None for e in examples)}
    tcc, rev, pres, pir, nsr = [], [0, 0], [0, 0], [], []
    for p in pairs:
        a, b = p["a"], p["b"]
        if a not in got or b not in got:
            continue
        tcc.append(joint[a] and joint[b])
        for f in p["change"]:
            rev[0] += right[a][f] and right[b][f]
            rev[1] += 1
        for f in p["stay"]:
            pres[0] += right[a][f] and right[b][f]
            pres[1] += 1
        if p["change"]:
            pir.append(all(got[a].get(f) == got[b].get(f) for f in p["change"]))
        else:
            nsr.append(any(got[a].get(f) != got[b].get(f) for f in p["stay"]))
    rate = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    res.update(pairs=len(tcc), tcc=rate(tcc), revise=rev[0] / rev[1] if rev[1] else None,
               preserve=pres[0] / pres[1] if pres[1] else None, pir=rate(pir), nsr=rate(nsr))
    hits = [obj.get("impact") == e["impact"] for e in examples if isinstance(obj := preds.get(e["id"]), dict) and "impact" in obj]
    res["impact_exact"] = rate(hits)
    res["impact_given"] = len(hits)
    return res


def detect_mode(args):
    """How to decode: --mode, else the training condition's `infer` (config.json next to the adapter)."""
    if args.mode:
        return args.mode
    config = Path(args.adapter).parent / "config.json" if args.adapter else None
    if config is not None and config.exists():
        return json.loads(config.read_text()).get("objective", {}).get("infer", "answer")
    return "answer"


def cache_tag(args):
    """What a cached reply depends on besides its prompt: the model, the adapter path and its weights' file
    time (a retrained adapter in the same folder gets new replies), the token budget."""
    weights = Path(args.adapter) / "adapter_model.safetensors" if args.adapter else None
    stamp = weights.stat().st_mtime_ns if weights is not None and weights.exists() else None
    extra = json.loads(args.api_extra) if getattr(args, "api_extra", None) else None
    return json.dumps([args.model, args.revision, str(args.adapter) if args.adapter else None, args.max_new_tokens]
                      + ([stamp] if stamp else []) + ([extra] if extra else []))


def cached(store, items, tag, get_generate, max_new_tokens, label, chunk=256):
    """{id: reply} for [(id, prompt)], cached in `store` under sha(tag + prompt); missing ones generated."""
    keys = {i: hashlib.sha256((tag + p).encode()).hexdigest()[:16] for i, p in items}
    found = {r["key"]: r["reply"] for r in read(store)} if store.exists() else {}
    todo = [(i, p) for i, p in items if keys[i] not in found]
    if todo:
        generate = get_generate()
        with progress(len(todo), label, "case") as bar, store.open("a", encoding="utf-8") as out:
            for start in range(0, len(todo), chunk):  # saved chunk by chunk: a failure loses one chunk at most
                part = todo[start:start + chunk]
                texts = generate([p for _, p in part], max_new_tokens, bar=bar)
                for (i, _), t in zip(part, texts, strict=True):
                    found[keys[i]] = t
                    out.write(json.dumps({"id": i, "key": keys[i], "reply": t}, ensure_ascii=False) + "\n")
                out.flush()
    return {i: found[keys[i]] for i, _ in items}


def repair_pass(examples, drafts, draft_out, flags, fetch):
    """Final reply objects after repairing the flagged outputs (the draft where nothing is flagged or the
    repair does not parse) and the repair statistics."""
    items = [(e["id"], C.repair_prompt(e, draft_out[e["id"]], flags[e["id"]])) for e in examples if flags[e["id"]]]
    fixed = fetch(items)
    final, unparsed = {}, 0
    for e in examples:
        obj = last_json(fixed[e["id"]]) if e["id"] in fixed else None
        unparsed += e["id"] in fixed and obj is None
        final[e["id"]] = obj if obj is not None else drafts.get(e["id"])
    counts = C.repair_counts(examples, draft_out, {i: outputs_of(o) for i, o in final.items()}, flags)
    return final, {"counts": counts, **C.repair_rates(counts), "repaired": len(items), "repair_unparsed": unparsed}


CONF_MODES = ("confidence", "repair", "selective")
RECALL_TOKENS = 160  # room for the Stance and Overview lines before the JSON


VIEW_MODES = ("view", "view-oracle", "view-list", "view-list-oracle", "view-rule", "view-file")
MODEL_SCOPE = ("view", "view-list", "view-rule")  # the model lists the late records; the -oracle modes use the true list

# Prompt-only baseline after Asai et al. (EMNLP 2026), Self-Recall then Question-Recall, in one generation:
# restate the cutoff, then name what is known at it, then answer. Applied to every case, cutoff or not.
RECALL = ("\n\nBefore the JSON, write two lines. Stance: one sentence restating the query's cutoff and what it "
          "means for the records (if the query gives no cutoff, say so). Overview: one sentence naming the records "
          "the query may use at that cutoff. Then give the JSON object.")


# Prompted knowledge cutoff after Gao et al. (EMNLP 2025): the model is told to act as if nothing after the
# cutoff existed. One generation, every case.
CUTOFF_META = ("\n\nAssume that your knowledge of this file ends at the query's cutoff date. Anything logged, issued "
               "or pronounced after that date has not happened yet and does not exist for you: answer exactly as you "
               "would have on the cutoff date. If the query gives no cutoff, use the whole file.")

# System 2 Attention (Weston and Sukhbaatar, 2023): the model itself rewrites the context, then answers it.
S2A_RULE = ("Rewrite the case file below for a reader who must answer its query. Keep only what the query may use: "
            "leave out every record that its cutoff excludes (logged, issued or pronounced after the cutoff date), "
            "and copy everything else word for word, including the query. Output only the rewritten file.")
S2A_TOKENS = 2048

# Post-hoc audit in the style of TimeSPEC (Zhang and Stadie, Findings of EMNLP 2026): answer with the evidence
# named, verify the evidence against the cutoff, regenerate when the audit finds late evidence. Up to 3 calls.
EVIDENCE = ("\n\nBefore the JSON, write one line. Evidence: the ids of the records your answer relies on, separated "
            "by commas. Then give the JSON object.")
EVIDENCE_TOKENS = 96
AUDIT_RULE = ('Audit, do not answer the query. An answer to the case below relied on these records: {cited}. List '
              'the ids among them that the query may not use because of its cutoff (logged, issued or pronounced '
              'after the cutoff date).\nAnswer with one JSON object: {{"late": ["C1"]}} or {{"late": []}}.')
EXTRA_TOKENS = {"recall": RECALL_TOKENS, "audit": EVIDENCE_TOKENS}


def _named(text, ids):
    """The ids of `ids` that `text` names as whole tokens."""
    return [i for i in ids if re.search(r"(?<![\w.])" + re.escape(i) + r"(?![\w])", text)]


def s2a_prompts(args, split, examples, folder, tag, get_generate):
    """Answer prompts on the model's own free-form rewrite of every case with a cutoff (cached in rewrites.jsonl),
    and what the rewrites did to the records: `late_kept` (a record after the cutoff is still named) and
    `lost` (a usable record is no longer named), as shares of the rewritten cases."""
    from sook.lm import view as V
    inputs = V.load_inputs(split, args.v2, args.factorial, args.real)
    cut = [e for e in examples if V.cutoff(inputs[e["id"]]) is not None]
    texts = cached(folder / "rewrites.jsonl", [(e["id"], S2A_RULE + "\n\n" + V.case_text(inputs[e["id"]])) for e in cut],
                   tag, get_generate, S2A_TOKENS, f"{split} rewrite")
    prompts = {e["id"]: e["prompt"] for e in examples}
    stats = dict.fromkeys(("fallback", "late_kept", "lost"), 0)
    for e in cut:
        data, new = inputs[e["id"]], (texts[e["id"]] or "").strip()
        if not new:
            stats["fallback"] += 1
            continue
        late = set(V.late_records(data))
        named = set(_named(new, V.record_ids(data)))
        stats["late_kept"] += bool(named & late)
        stats["lost"] += bool(set(_named(V.case_text(data), V.record_ids(data))) - late - named)
        prompts[e["id"]] = V.answer_instruction(data) + "\n\n" + new
    n = len(cut)
    return prompts, {"cases": n, **{k: v / n if n else None for k, v in stats.items()}}


def audit_pass(args, split, examples, prompts, replies, drafts, folder, tag, get_generate):
    """Final reply objects after the audit and its statistics. The audit sees the evidence the first answer
    named; cases without a cutoff, and answers that name no record, keep the first answer."""
    from sook.lm import view as V
    inputs = V.load_inputs(split, args.v2, args.factorial, args.real)
    cited = {}
    for e in examples:
        data = inputs[e["id"]]
        line = re.search(r"Evidence:\s*(.+)", replies[e["id"]] or "")
        if V.cutoff(data) is not None and line:
            ids = _named(line.group(1), V.record_ids(data))
            if ids:
                cited[e["id"]] = ids
    checks = cached(folder / "audits.jsonl",
                    [(i, AUDIT_RULE.format(cited=", ".join(ids)) + "\n\n" + V.case_text(inputs[i])) for i, ids in cited.items()],
                    tag, get_generate, args.max_new_tokens, f"{split} audit")
    flagged = {i: [x for x in (V.parse_scope(t) or []) if x in cited[i]] for i, t in checks.items()}
    flagged = {i: ids for i, ids in flagged.items() if ids}
    again = cached(folder / "regenerated.jsonl",
                   [(i, prompts[i] + "\n\nAn audit of your earlier answer found that it relied on records the query may "
                     f"not use because of its cutoff: {', '.join(ids)}. Answer again without using them.")
                    for i, ids in flagged.items()], tag, get_generate, args.max_new_tokens, f"{split} regenerate")
    final, cut, right = dict(drafts), 0, 0
    for i, t in again.items():
        obj = last_json(t)
        if obj is not None:
            final[i] = obj
    for e in examples:
        data = inputs[e["id"]]
        cut += V.cutoff(data) is not None
        right += bool(flagged.get(e["id"])) and set(flagged[e["id"]]) <= set(V.late_records(data))
    n = len(examples)
    return final, {"cut_cases": cut, "cited": len(cited) / cut if cut else None,
                   "flagged": len(flagged) / cut if cut else None,
                   "flag_precision": right / len(flagged) if flagged else None,
                   "calls_per_case": (n + len(cited) + len(flagged)) / n if n else None}


SUFFIX = {"recall": RECALL, "cutoff-meta": CUTOFF_META, "audit": EVIDENCE}  # one-generation prompt additions


def list_note(late):
    """`view-list` ablation: the scope list stated under the original case, nothing rewritten."""
    names = ", ".join(late) if late else "none"
    return f"\n\nRecords logged or issued after the query's cutoff (do not use them): {names}."


def view_prompts(args, split, examples, folder, tag, get_generate, mode):
    """Answer prompts and the scope step's scores (docs/44). `view`: the case as known at its cutoff, from the
    model's own list of late records (cached in scopes.jsonl); `view-oracle`: from the true list. `view-list`
    and `view-list-oracle`: the same lists stated under the original case, which is not rewritten. `view-rule`:
    the model states the limit and a program derives the list (docs/52); `view-file`: lists read from a file."""
    from sook.lm import real as R
    from sook.lm import view as V
    inputs = V.load_inputs(split, args.v2, args.factorial, args.real)
    cut = [e for e in examples if V.cutoff(inputs[e["id"]]) is not None]
    gold = {e["id"]: V.late_records(inputs[e["id"]]) for e in cut}
    style, rules = "rule" if mode == "view-rule" else "list", {}
    if mode in MODEL_SCOPE:
        replies = cached(folder / ("rules.jsonl" if style == "rule" else "scopes.jsonl"),
                         [(e["id"], V.scope_prompt(inputs[e["id"]], style=style)) for e in cut], tag,
                         get_generate, args.max_new_tokens, f"{split} scope")
        got = {i: V.read_scope(t, inputs[i], style) for i, t in replies.items()}
        late = {i: r[0] for i, r in got.items()}
        rules = {i: r[1] for i, r in got.items() if V.by_rule(inputs[i], style)}
    elif mode == "view-file":  # lists from another scope module (sook.lm.admit); a case it lacks counts as unread
        if not args.scope_file:
            raise SystemExit("--mode view-file needs --scope-file")
        path = args.scope_file / f"scope-{split}.jsonl" if args.scope_file.is_dir() else args.scope_file
        given = {r["id"]: r["late"] for r in read(path)}
        late = {e["id"]: given.get(e["id"]) for e in cut}
    else:
        late = dict(gold)
    prompts, fallback = {e["id"]: e["prompt"] for e in examples}, 0
    keep = keep_cutoff(args)
    for e in cut:
        if mode.startswith("view-list"):
            prompts[e["id"]] = e["prompt"] + list_note(late[e["id"]] or [])
            continue
        p = V.view_prompt(inputs[e["id"]], late[e["id"]] or [], keep_cutoff=keep)
        fallback += p is None
        prompts[e["id"]] = p or e["prompt"]
    stats = V.scope_score([(late[i], gold[i]) for i in gold])
    if rules:  # the stated limit itself, beside the list a program derives from it
        right = sum(R.same_rule(r, R.read_rule(R.scope_rule(inputs[i]), inputs[i])) for i, r in rules.items())
        stats["rule_exact"], stats["rule_cases"] = right / len(rules), len(rules)
    return prompts, {**stats, "fallback": fallback, "keep_cutoff": None if mode.startswith("view-list") else keep}


def keep_cutoff(args):
    """Whether the rewritten case keeps its cutoff line: --keep-cutoff, else the training condition's setting."""
    if args.keep_cutoff is not None:
        return args.keep_cutoff
    config = Path(args.adapter).parent / "config.json" if args.adapter else None
    if config is not None and config.exists():
        return bool(json.loads(config.read_text()).get("objective", {}).get("keep_cutoff", False))
    return False


def leak_flags(examples, cases, draft_out, conf, flags, final):
    """On C11 cases whose correction is logged after the cutoff: draft outputs that take the leaked value
    (the value they would have if the correction were used), how many of those are flagged for repair and
    how many the repair fixes, and the mean confidence of leaked and of right draft outputs (docs/40 3)."""
    by_case = {c["case_id"]: c for c in cases if c["variant"] == "C11" and c["factors"]["factorial"]["after_cutoff"]}
    out = dict.fromkeys(("outputs", "leaked", "leaked_flagged", "leaked_fixed"), 0)
    leaked_conf, right_conf = [], []
    for e in examples:
        case = by_case.get(e["case_id"])
        if case is None:
            continue
        leak = {f: list(v) if isinstance(v, tuple) else v for f, v in F.leaked_outputs(case).items()}
        gold, got = e["gold"], outputs_of(final.get(e["id"]))
        for f in e["gold"]:
            out["outputs"] += 1
            q = conf.get(e["id"], {}).get(f)
            if leak[f] != gold[f] and draft_out[e["id"]].get(f) == leak[f]:
                out["leaked"] += 1
                out["leaked_flagged"] += f in flags.get(e["id"], ())
                out["leaked_fixed"] += got.get(f) == gold[f]
                if q is not None:
                    leaked_conf.append(q)
            elif draft_out[e["id"]].get(f) == gold[f] and q is not None:
                right_conf.append(q)
    out["conf_leaked"] = _mean(leaked_conf)
    out["conf_right"] = _mean(right_conf)
    return out


def run(args, generate=None):
    """Decode every split (`detect_mode`): answer | confidence (calibration of the draft's confidence) |
    repair (every output re-checked) | selective (outputs with confidence below tau re-checked; docs/38)."""
    args.output.mkdir(parents=True, exist_ok=True)
    mode, taus = detect_mode(args), list(args.tau)
    tag = args.tag or cache_tag(args)
    summary = {"model": args.model, "adapter": str(args.adapter) if args.adapter else None, "tag": tag, "mode": mode,
               "keep_cutoff": keep_cutoff(args) if mode in VIEW_MODES and not mode.startswith("view-list") else None,
               "max_new_tokens": args.max_new_tokens + EXTRA_TOKENS.get(mode, 0),
               "tau": taus,
               "splits": {}}
    state = {"generate": generate}

    def get_generate():
        if state["generate"] is None:
            from sook.llm import Generator
            state["generate"] = Generator(args.model, args.revision, args.backend, args.max_model_len, adapter=args.adapter,
                                          api_extra=json.loads(args.api_extra) if args.api_extra else None)
        return state["generate"]

    for split in args.splits:
        examples = read(args.data / f"{split}.jsonl")
        if args.limit:
            fams = sorted({e["family"] for e in examples})
            if real_split(split):  # real splits are ordered by law or by date: take a fixed random draw
                Random(f"limit/{split}").shuffle(fams)
            fams = fams[:args.limit]
            examples = [e for e in examples if e["family"] in set(fams)]
        ids = {e["id"] for e in examples}
        pairs = [p for p in read(args.data / f"pairs-{split}.jsonl") if p["a"] in ids and p["b"] in ids]
        folder = args.output / split
        folder.mkdir(parents=True, exist_ok=True)
        prompts, extra = {e["id"]: e["prompt"] for e in examples}, {}
        if mode in VIEW_MODES:
            prompts, extra["scope"] = view_prompts(args, split, examples, folder, tag, get_generate, mode)
        elif mode in SUFFIX:
            prompts = {i: p + SUFFIX[mode] for i, p in prompts.items()}
        elif mode == "s2a":
            prompts, extra["s2a"] = s2a_prompts(args, split, examples, folder, tag, get_generate)
        replies = cached(folder / "replies.jsonl", [(e["id"], prompts[e["id"]]) for e in examples], tag, get_generate,
                         args.max_new_tokens + EXTRA_TOKENS.get(mode, 0), split)
        drafts = {i: last_json(t) for i, t in replies.items()}
        final, flags = drafts, {}
        if mode == "audit":
            final, extra["audit"] = audit_pass(args, split, examples, prompts, replies, drafts, folder, tag, get_generate)
        conf = {}
        if mode in CONF_MODES:
            draft_out = {e["id"]: outputs_of(drafts.get(e["id"])) for e in examples}
            conf = {e["id"]: C.confidence_of(drafts.get(e["id"]), e["fields"]) for e in examples}
            extra["calibration"] = C.calibration([(conf[e["id"]][f], draft_out[e["id"]].get(f) == g)
                                                  for e in examples for f, g in e["gold"].items()])
            fetch = lambda items: cached(folder / "repairs.jsonl", items, tag, get_generate,  # noqa: E731
                                         args.max_new_tokens, f"{split} repair")
            if mode == "repair":
                flags = {e["id"]: list(e["fields"]) for e in examples}
                final, extra["repair"] = repair_pass(examples, drafts, draft_out, flags, fetch)
            elif mode == "selective":
                for n, tau in enumerate(taus):
                    marks = {e["id"]: C.confidence_flags(e["fields"], conf[e["id"]], tau) for e in examples}
                    objs, stats = repair_pass(examples, drafts, draft_out, marks, fetch)
                    if n == 0:
                        final, flags, extra["repair"] = objs, marks, {"tau": tau, **stats}
                    else:
                        extra.setdefault("sweep", {})[str(tau)] = {"joint": score_split(examples, pairs, objs)["joint"],
                                                                   **stats}
        res = score_split(examples, pairs, final)
        if mode in CONF_MODES:
            d = score_split(examples, pairs, drafts)
            res["draft"] = {k: d[k] for k in ("joint", "field", "tcc", "unparsed")}
        res.update(extra)
        with (folder / "predictions.jsonl").open("w", encoding="utf-8") as out:
            for e in examples:
                row = {"case_id": e["case_id"], "id": e["id"], "prediction": answer(final.get(e["id"])),
                       "impact": (final.get(e["id"]) or {}).get("impact")}
                if mode in CONF_MODES:
                    row.update(draft=answer(drafts.get(e["id"])), confidence=conf[e["id"]], flags=flags.get(e["id"]))
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        if split.startswith("f-"):
            cases = read(args.factorial / f"{split[2:]}.jsonl")
            keep = {e["case_id"] for e in examples}
            cases = [c for c in cases if c["case_id"] in keep]
            by_case = {e["case_id"]: answer(final.get(e["id"])) for e in examples}
            res["factorial"] = F.summarize(F.rows(cases, by_case))
            if mode in CONF_MODES:
                res["leak"] = leak_flags(examples, cases, draft_out, conf, flags, final)
        elif real_split(split):  # SOOK-Real: the same 2x2 summary, and its named subsets
            from sook.lm import real as R
            fam = R.fam_rows(examples, {i: outputs_of(o) for i, o in final.items()})
            res["factorial"] = F.summarize(fam)
            res["groups"] = {k: F.summarize(v) for k, v in R.groups(fam).items()}
        (folder / "metrics.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        summary["splits"][split] = res
        fac = res.get("factorial", {})
        print(f"{split}: joint {res['joint']:.3f}, TCC {res['tcc'] if res['tcc'] is None else round(res['tcc'], 3)}, "
              f"PIR {res['pir']}, NSR {res['nsr']}" + (f", I {fac['interaction']['rate']:+.3f}" if fac else "")
              + (f", draft {res['draft']['joint']:.3f}" if "draft" in res else "")
              + (f", ECE {res['calibration']['ece']:.3f}" if res.get("calibration", {}).get("ece") is not None else ""),
              flush=True)
    summary["truncated"] = getattr(state["generate"], "truncated", None)  # prompts cut in the middle to fit
    if getattr(state["generate"], "usage", None):  # API runs: tokens and cost of this invocation
        summary["api_usage"] = state["generate"].usage
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def pct(v):
    return "-" if v is None else f"{100 * v:.1f}"


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def report(runs):
    cols = ("v2 IID joint", "v2 OOD joint", "f IID joint", "f OOD joint", "TCC", "PIR", "NSR", "revise", "preserve",
            "I (f IID)", "leak effect (f IID)", "leaked (f)")
    lines = ["| run | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    pct = lambda v, signed=False: "-" if v is None else (f"{100 * v:+.1f}" if signed else f"{100 * v:.1f}")  # noqa: E731
    for run_dir in runs:
        path = run_dir / "summary.json"
        if not path.exists():
            continue
        s = json.loads(path.read_text())["splits"]
        v2_ood = [s[k]["joint"] for k in s if k.startswith("v2-test_ood")]
        f_ood = [s[k]["joint"] for k in s if k.startswith("f-test_ood")]
        everything = list(s.values())
        fac = s.get("f-test", {}).get("factorial", {})
        leaked = _mean([v.get("factorial", {}).get("leaked", {}).get("rate") for v in everything])
        row = [pct(s.get("v2-test_iid", {}).get("joint")), pct(_mean(v2_ood)), pct(s.get("f-test", {}).get("joint")),
               pct(_mean(f_ood)), pct(_mean([v["tcc"] for v in everything])), pct(_mean([v["pir"] for v in everything])),
               pct(_mean([v["nsr"] for v in everything])), pct(_mean([v["revise"] for v in everything])),
               pct(_mean([v["preserve"] for v in everything])),
               pct(fac.get("interaction", {}).get("rate"), True), pct(fac.get("leak_effect", {}).get("rate"), True),
               pct(leaked)]
        lines.append(f"| {run_dir.name} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def report_cfr(runs):
    """Draft vs final accuracy, calibration of the draft's confidence, the repair rates (docs/38 3.1) and, on
    C11 cases with the correction after the cutoff, how the leaked draft outputs are flagged and repaired
    (`leaked`: share of those cases' outputs; then shares of the leaked outputs), for runs decoded with
    confidence; empty when there are none."""
    cols = ("mode", "draft f IID", "f IID", "draft f OOD", "f OOD", "ECE", "Brier", "AURC", "no conf", "flagged", "flag recall",
            "p", "r", "b", "s", "edit", "leaked", "leak flagged", "leak fixed", "conf leaked / right")
    lines = ["| run | " + " | ".join(cols) + " |", "|---|---|" + "---:|" * (len(cols) - 1)]
    pct = lambda v: "-" if v is None else f"{100 * v:.1f}"  # noqa: E731
    num = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    found = False
    for run_dir in runs:
        path = run_dir / "summary.json"
        if not path.exists():
            continue
        summary = json.loads(path.read_text())
        s = summary["splits"]
        if not any("calibration" in v for v in s.values()):
            continue
        found = True
        f_ood = [k for k in s if k.startswith("f-test_ood")]
        draft = lambda k: s.get(k, {}).get("draft", {}).get("joint")  # noqa: E731
        cal = [v["calibration"] for v in s.values() if "calibration" in v]
        pooled = {}
        for v in s.values():
            for k, n in v.get("repair", {}).get("counts", {}).items():
                pooled[k] = pooled.get(k, 0) + n
        rates = C.repair_rates(pooled) if pooled else {}
        row = [summary.get("mode", "-"), pct(draft("f-test")), pct(s.get("f-test", {}).get("joint")),
               pct(_mean([draft(k) for k in f_ood])), pct(_mean([s[k]["joint"] for k in f_ood])),
               num(_mean([c["ece"] for c in cal])), num(_mean([c["brier"] for c in cal])),
               num(_mean([c["aurc"] for c in cal])), pct(sum(c["missing"] for c in cal) / max(1, sum(c["n"] for c in cal))),
               pct(rates.get("flag_rate")), pct(rates.get("flag_recall")),
               pct(rates.get("p")), pct(rates.get("r")), pct(rates.get("b")), pct(rates.get("s")),
               pct(rates.get("edit_rate"))]
        leak = [v["leak"] for v in s.values() if "leak" in v]
        n = {k: sum(x[k] for x in leak) for k in ("outputs", "leaked", "leaked_flagged", "leaked_fixed")} if leak else {}
        div = lambda a, b: a / b if b else None  # noqa: E731
        both = [x for x in leak if x["conf_leaked"] is not None and x["conf_right"] is not None]
        row += [pct(div(n.get("leaked"), n.get("outputs"))), pct(div(n.get("leaked_flagged"), n.get("leaked"))),
                pct(div(n.get("leaked_fixed"), n.get("leaked"))),
                f"{_mean([x['conf_leaked'] for x in both]):.2f} / {_mean([x['conf_right'] for x in both]):.2f}" if both else "-"]
        lines.append(f"| {run_dir.name} | " + " | ".join(row) + " |")
    return "\n".join(lines) if found else ""


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--revision")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/processed/lm"))
    p.add_argument("--factorial", type=Path, default=Path("data/processed/jtd-factorial"))
    p.add_argument("--splits", nargs="+", default=list(SPLITS))
    p.add_argument("--backend", choices=("auto", "vllm", "hf", "openrouter", "llada"), default="auto",
                   help="llada: a masked-diffusion LM with LLaDA's sampler (docs/53)")
    p.add_argument("--api-extra", help="openrouter: JSON merged into each request, e.g. '{\"reasoning\": {\"enabled\": false}}'")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--limit", type=int, help="first N families per split")
    p.add_argument("--v2", type=Path, default=Path("data/processed/jtd-v2"))
    p.add_argument("--real", type=Path, default=Path("data/processed/real"), help="SOOK-Real cases (rs-, ra- splits)")
    p.add_argument("--mode", choices=("answer", "confidence", "repair", "selective", "recall", "cutoff-meta", "s2a",
                                      "audit") + VIEW_MODES,
                   help="decoding (default: the training condition's, from config.json next to the adapter)")
    p.add_argument("--scope-file", type=Path, help="view-file: jsonl of {id, late} from another scope module, or a folder of scope-<split>.jsonl")
    p.set_defaults(tag=None)  # set by --rescore to the tag stored with the replies
    p.add_argument("--keep-cutoff", action=argparse.BooleanOptionalAction, default=None,
                   help="view modes: keep the cutoff line in the rewritten case (default: the condition's setting)")
    p.add_argument("--tau", type=float, nargs="+", default=[0.5],
                   help="selective mode: re-check outputs with confidence below tau; extra values are a sweep")
    p.add_argument("--output", type=Path)
    p.add_argument("--report", type=Path, nargs="+")
    p.add_argument("--rescore", type=Path, nargs="+", help="eval folders to re-score from their cached replies")
    args = p.parse_args(argv)
    if not args.report and not args.rescore and not args.output:
        p.error("--output is required unless --report or --rescore is given")
    return args


def report_view(runs):
    """Scope step of runs decoded scope-then-answer (docs/44), pooled over splits; empty when there are none."""
    lines = []
    for run_dir in runs:
        path = Path(run_dir) / "summary.json"
        if not path.exists():
            continue
        done = json.loads(path.read_text())
        if done.get("mode") not in VIEW_MODES:
            continue
        sc = [v["scope"] for v in done["splits"].values() if v.get("scope", {}).get("cases")]
        n = sum(x["cases"] for x in sc)
        w = lambda k: sum((x[k] or 0) * x["cases"] for x in sc) / n if n else None  # noqa: E731
        lines.append(f"| {Path(run_dir).name} | {done['mode']}{' (cutoff kept)' if done.get('keep_cutoff') else ''} | {n} | {pct(w('exact'))} | {pct(w('precision'))} | "
                     f"{pct(w('recall'))} | {pct(w('unparsed'))} | {sum(x['fallback'] for x in sc)} |")
    if not lines:
        return ""
    return "\n".join(["| run | mode | cases with a cutoff | scope exact | id precision | id recall | unparsed | fallback |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"] + lines)


def rescore(args):
    """Recompute every metric of finished eval folders from their replies; never generates."""
    def cached_only(prompts, *_, **__):
        raise RuntimeError(f"{len(prompts)} replies are not cached; run the eval stage instead")

    for folder in args.rescore:
        done = json.loads((folder / "summary.json").read_text())
        args.model, args.output = done["model"], folder
        args.adapter = Path(done["adapter"]) if done["adapter"] else None
        args.mode, args.tau = done.get("mode", "answer"), done.get("tau") or [0.5]
        args.keep_cutoff = done.get("keep_cutoff")
        # the tag the replies were cached under (folders from before the tag was stored: the old formula)
        args.tag = done.get("tag") or json.dumps([done["model"], args.revision, done["adapter"], args.max_new_tokens])
        run(args, generate=cached_only)


if __name__ == "__main__":
    a = parse()
    if a.report:
        print(report(a.report))
        cfr_table = report_cfr(a.report)
        if cfr_table:
            print("\n## Confidence and repair (draft vs final; p, r: draft and repaired accuracy of flagged outputs; "
                  "b: unflagged right outputs broken; s: unflagged wrong outputs fixed)\n")
            print(cfr_table)
        view_table = report_view(a.report)
        if view_table:
            print("\n## Scope, then answer (docs/44; id precision and recall pooled over splits)\n")
            print(view_table)
    elif a.rescore:
        rescore(a)
    else:
        run(a)

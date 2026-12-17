"""Admissibility scoring of records with an embedding model: another scope module (docs/52, candidate C).

Scope, then answer needs the set of records a case's constraint excludes. Here an encoder scores every record of
a file against the file's question and constraint; records under a threshold are the excluded ones, and the list
goes to the answer step through `python -m sook.lm.evaluate --mode view-file --scope-file ...`.

  eval    scores of a frozen encoder (no --scorer: cosine similarity, experiment E1) or of a trained scorer:
          AUROC of usable against excluded records, the boundary pair (the oldest usable record against the
          excluded record nearest the limit), the mean score by signed distance to the limit, and at the dev
          threshold the excluded set (exact, precision, recall) and the top record
  train   bi    C1: cosine of separately encoded query and record, with a learned scale and offset
          cross C2: the query and the record encoded together, a linear head
          --loss bce        one usable / excluded label per record
                 trpo       TPOUR-style supervision: the record that applies against the others of the file,
                            lambda * InfoNCE + (1 - lambda) * preference against the frozen initial scores
                 bce+pref   bce + the same preference term over (usable, excluded) pairs
                 bce+cons   bce + equal scores when the cutoff moves without crossing a record's date

  python -m sook.lm.admit eval --encoder intfloat/multilingual-e5-base --splits rs-test rc-test rt-test rk-test \\
      --output experiments/runs/admit/frozen-multilingual-e5-base
  python -m sook.lm.admit train --encoder facebook/mcontriever --kind bi --loss bce --train rs-train rc-train \\
      rj-train rt-train --dev rs-dev rc-dev rj-dev rt-dev --output experiments/runs/admit/bi-bce-s777

TPOUR (Kim et al., ICML 2026) trains a retriever to prefer the document of the query's period; its reference
encoder is a momentum copy and its negatives come from a queue. The `trpo` loss here keeps the objective and
replaces both with the frozen initial encoder and the other records of the file, so it is a TPOUR-style
baseline, not a reproduction. `tiny` is a small character model for tests and CPU smoke runs, never a result.
"""
import argparse
from collections import defaultdict
from datetime import date
import json
import math
from pathlib import Path
from random import Random

from sook.lm import real as R

LOSSES = ("bce", "trpo", "bce+pref", "bce+cons")
GAP_BINS = (-20, -5, -2, -1, -0.25, 0, 0.25, 1, 2, 5, 20)  # years from the limit to the record's date (0 = the limit)


# --- items: one query and its records per case with a constraint ------------------------------------

def record_lines(case):
    """({record id: its lines in the case text}, the case text without any record: question and constraint).
    Read off the renderer itself: the text of the case over one record, minus the text over none."""
    empty = R.text(case, []).split("\n")
    docs = {}
    for r in case["records"]:
        one = R.text(case, [r]).split("\n")
        head = next((i for i, (x, y) in enumerate(zip(one, empty, strict=False)) if x != y), len(empty))
        docs[r["id"]] = "\n".join(one[head:len(one) - (len(empty) - head)])
    return docs, "\n".join(empty)


def _years(a, b):
    """Years from date b to date a, as far as both are written (None when either is not a date)."""
    a, b = R.stamp(a), R.stamp(b)
    if a is None or b is None:
        return None
    if min(len(a), len(b)) < 3:
        return float(a[0] - b[0])
    return (date(*a) - date(*b)).days / 365.25


def item(case_id, case):
    """The scoring item of a case with a constraint: query, records with label (1 usable, 0 excluded) and the
    signed distance of each record's date to the limit in years (None where the limit is not a stated date)."""
    docs, query = record_lines(case)
    late, rule = set(R.late_records(case)), R.scope_rule(case)
    gold = set(R.golds(case).values())
    rows = []
    for r in case["records"]:
        one = rule.get(r.get("field")) if rule is not None and "until" not in rule else rule
        gap = _years(r[R.BY[R.kind(case)][one["by"]]], one["until"]) if one and one.get("until") else None
        rows.append({"id": r["id"], "text": docs[r["id"]], "usable": int(r["id"] not in late), "gap": gap,
                     "applies": int(r["id"] in gold)})
    return {"id": case_id, "kind": R.kind(case), "query": query, "records": rows}


def load(splits, real, limit=None, seed=0):
    """Items of the cases with a constraint in the given splits (rs-test, rc-train, ...); `limit` per split."""
    out = []
    for split in splits:
        cases = sorted(R.load_inputs(split, real).items())
        rows = [item(i, c) for i, c in cases if c["cutoff"] is not None]
        if limit and len(rows) > limit:
            rows = Random(f"admit/{seed}/{split}").sample(rows, limit)
        out += rows
    return out


def stay_query(case, rng):
    """The query of the same file with its cutoff moved without crossing any record's date; None when the kind's
    limit is not a date of our own sentence, or there is no other date."""
    rule = R.scope_rule(case)
    if rule is None or "until" not in rule or rule["until"] is None or R.kind(case) in ("cited",):
        return None
    key, x = R.BY[R.kind(case)][rule["by"]], case["cutoff"]
    dates = sorted(r[key] for r in case["records"])
    lo = max((d for d in dates if d <= x), default=None)
    hi = min((d for d in dates if d > x), default=None)
    if lo is None or len(x) not in (4, 10):
        return None
    if len(x) == 4:
        top = int(hi) - 1 if hi else int(case.get("target", x))
        choices = [f"{y:04d}" for y in range(int(lo), top + 1) if f"{y:04d}" != x]
    else:
        a = date.fromisoformat(lo).toordinal()
        b = date.fromisoformat(hi).toordinal() - 1 if hi else date.fromisoformat(case.get("target", x)).toordinal()
        choices = [date.fromordinal(rng.randint(a, b)).isoformat() for _ in range(4)] if b > a else []
        choices = [c for c in choices if c != x]
    if not choices:
        return None
    moved = dict(case, cutoff=rng.choice(choices))
    return record_lines(dict(moved, text=R.text(moved)))[1]


# --- metrics ----------------------------------------------------------------------------------------

def auroc(pos, neg):
    """P(a usable record scores above an excluded one), ties counted half; None when either side is empty."""
    if not pos or not neg:
        return None
    ranked = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    total, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        total += sum(lab for _, lab in ranked[i:j]) * ((i + 1 + j) / 2)  # mean rank of the tie group
        i = j
    return (total - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def boundary_pair(rows, scores):
    """For a file with both sides: does the usable record farthest from the limit score above the excluded record
    nearest to it? None when the file has one side only or no dated distance."""
    use = [(r["gap"], s) for r, s in zip(rows, scores, strict=True) if r["usable"] and r["gap"] is not None]
    out = [(r["gap"], s) for r, s in zip(rows, scores, strict=True) if not r["usable"] and r["gap"] is not None]
    if not use or not out:
        return None
    return min(use)[1] > min(out)[1]


def best_threshold(items, scores):
    """The score under which a record counts as excluded, chosen for the most exactly right sets."""
    cuts = sorted({s for sc in scores for s in sc})
    cuts = [cuts[0] - 1.0] + [(a + b) / 2 for a, b in zip(cuts, cuts[1:], strict=False)] + [cuts[-1] + 1.0]
    if len(cuts) > 400:
        cuts = cuts[::len(cuts) // 400]

    def exact(t):
        return sum(all((s >= t) == bool(r["usable"]) for r, s in zip(it["records"], sc, strict=True))
                   for it, sc in zip(items, scores, strict=True))
    return max(cuts, key=exact)


def late_list(it, scores, threshold):
    return [r["id"] for r, s in zip(it["records"], scores, strict=True) if s < threshold]


def summarize(items, scores, threshold=None):
    """Metrics of one set of items; with a threshold also the excluded sets it gives."""
    pos = [s for it, sc in zip(items, scores, strict=True) for r, s in zip(it["records"], sc, strict=True) if r["usable"]]
    neg = [s for it, sc in zip(items, scores, strict=True) for r, s in zip(it["records"], sc, strict=True) if not r["usable"]]
    pairs = [p for it, sc in zip(items, scores, strict=True) if (p := boundary_pair(it["records"], sc)) is not None]
    within = [a for it, sc in zip(items, scores, strict=True)
              if (a := auroc([s for r, s in zip(it["records"], sc, strict=True) if r["usable"]],
                             [s for r, s in zip(it["records"], sc, strict=True) if not r["usable"]])) is not None]
    top = [it["records"][max(range(len(sc)), key=sc.__getitem__)]["applies"] for it, sc in zip(items, scores, strict=True)
           if sum(r["applies"] for r in it["records"]) == 1]
    bins = defaultdict(list)
    for it, sc in zip(items, scores, strict=True):
        for r, s in zip(it["records"], sc, strict=True):
            if r["gap"] is not None:
                edge = next((e for e in GAP_BINS if r["gap"] <= e), None)
                bins["over" if edge is None else edge].append(s)
    out = {"cases": len(items), "records": len(pos) + len(neg), "excluded": len(neg), "auroc": auroc(pos, neg),
           "auroc_within_file": sum(within) / len(within) if within else None,
           "boundary_pair": sum(pairs) / len(pairs) if pairs else None, "boundary_pairs": len(pairs),
           "top1": sum(top) / len(top) if top else None,
           "score_by_gap": {str(k): round(sum(v) / len(v), 4) for k, v in sorted(bins.items(), key=lambda kv: (kv[0] == "over", kv[0] if kv[0] != "over" else 0))}}
    if threshold is not None:
        exact = tp = fp = fn = 0
        for it, sc in zip(items, scores, strict=True):
            p, g = set(late_list(it, sc, threshold)), {r["id"] for r in it["records"] if not r["usable"]}
            exact += p == g
            tp, fp, fn = tp + len(p & g), fp + len(p - g), fn + len(g - p)
        nothing = sum(all(r["usable"] for r in it["records"]) for it in items)  # what excluding nothing would score
        out.update(threshold=threshold, exact=exact / len(items) if items else None,
                   exact_if_nothing_excluded=nothing / len(items) if items else None,
                   precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None)
    return out


# --- encoders and scorers (torch) -------------------------------------------------------------------

def tiny_encoder(dim=64, buckets=512, max_length=512):
    """A small character model (hashed characters, one transformer layer, mean pooling): tests and smoke runs."""
    import torch
    from torch import nn

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.dim, self.name = dim, "tiny"
            self.embed, self.place = nn.Embedding(buckets + 1, dim, padding_idx=0), nn.Embedding(max_length, dim)
            self.layer = nn.TransformerEncoderLayer(dim, 4, dim * 2, dropout=0.0, batch_first=True)

        def forward(self, texts):
            ids = torch.zeros(len(texts), min(max_length, max(len(t) for t in texts)), dtype=torch.long)
            for i, t in enumerate(texts):
                tail = t[-ids.shape[1]:]  # the constraint is at the end of a query
                ids[i, :len(tail)] = torch.tensor([1 + ord(c) % buckets for c in tail])
            ids = ids.to(self.embed.weight.device)
            mask = ids == 0
            x = self.layer(self.embed(ids) + self.place(torch.arange(ids.shape[1], device=ids.device)), src_key_padding_mask=mask)
            return (x * ~mask[..., None]).sum(1) / (~mask).sum(1, keepdim=True).clamp(min=1)
    return Tiny()


def hf_encoder(name, pooling="mean", max_length=384, lora=0, revision=None):
    """A Hugging Face text encoder, trainable: mean, cls or last-token pooling; LoRA on its linear layers when
    `lora` is a rank, else every weight."""
    from torch import nn
    from transformers import AutoModel, AutoTokenizer

    class HF(nn.Module):
        def __init__(self):
            super().__init__()
            self.name = name
            self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision,
                                                           **({"padding_side": "left"} if pooling == "last" else {}))
            model = AutoModel.from_pretrained(name, revision=revision)
            if lora:
                from peft import LoraConfig, get_peft_model
                model = get_peft_model(model, LoraConfig(r=lora, lora_alpha=2 * lora, lora_dropout=0.0, target_modules="all-linear"))
            self.model, self.dim = model, model.config.hidden_size

        def forward(self, texts):
            batch = self.tokenizer(list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            batch = batch.to(next(self.model.parameters()).device)
            states = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"]
            if pooling == "cls":
                return states[:, 0]
            if pooling == "last":  # left padding: the last position is the last token
                return states[:, -1]
            return (states * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
    return HF()


def make_scorer(encoder, kind, query_prefix="", doc_prefix=""):
    """Raw scores: `bi` the cosine of query and record, `cross` a linear head on the two encoded together.
    `logit` maps a raw score to the usable / excluded logit (a learned scale and offset; calibrate() sets the start)."""
    import torch
    from torch import nn

    class Scorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder, self.kind = encoder, kind
            self.scale, self.offset = nn.Parameter(torch.tensor(1.0)), nn.Parameter(torch.tensor(0.0))
            self.head = nn.Linear(encoder.dim, 1) if kind == "cross" else None

        def forward(self, queries, docs, owner):
            """Scores of `docs`, each against the query at its index in `owner`."""
            if self.kind == "cross":
                texts = [f"{query_prefix}{queries[o]}\n{doc_prefix}{d}" for d, o in zip(docs, owner, strict=True)]
                return self.head(self.encoder(texts)).squeeze(-1)
            q = nn.functional.normalize(self.encoder([query_prefix + t for t in queries]).float(), dim=-1)
            d = nn.functional.normalize(self.encoder([doc_prefix + t for t in docs]).float(), dim=-1)
            return (q[torch.tensor(owner, device=q.device)] * d).sum(-1)

        def logit(self, raw):
            return self.scale * raw + self.offset
    return Scorer()


def calibrate(scorer, items, batch):
    """Start a bi scorer's logit at 20 * (cosine - the median cosine of the data): a cosine alone spans too little
    for a logit, and where it sits differs by encoder."""
    import torch
    if scorer.kind != "bi" or not items:
        return
    raw = sorted(s for sc in score(scorer, items[:200], batch) for s in sc)
    with torch.no_grad():
        scorer.scale.fill_(20.0)
        scorer.offset.fill_(-20.0 * raw[len(raw) // 2])


PRESETS = (  # (part of the encoder's name, pooling, query prefix, record prefix): each model card's own usage
    ("e5", "mean", "query: ", "passage: "),
    ("Qwen3-Embedding", "last", "Instruct: Given a question and the limit it sets on the records that may be used, "
                                "retrieve the records that may be used\nQuery: ", ""),
    ("bge-m3", "cls", "", ""),
)


def with_preset(args):
    """Pooling and prefixes left unset take the encoder's preset (mean pooling and no prefix when it has none)."""
    pooling, query, doc = next((p[1:] for p in PRESETS if p[0].lower() in args.encoder.lower()), ("mean", "", ""))
    args.pooling = args.pooling or pooling
    args.query_prefix = query if args.query_prefix is None else args.query_prefix
    args.doc_prefix = doc if args.doc_prefix is None else args.doc_prefix
    return args


def build(args):
    import torch
    with_preset(args)
    enc = tiny_encoder() if args.encoder == "tiny" else hf_encoder(args.encoder, args.pooling, args.max_length, args.lora, args.revision)
    scorer = make_scorer(enc, args.kind, args.query_prefix, args.doc_prefix)
    return scorer.to("cuda" if torch.cuda.is_available() else "cpu")


def score(scorer, items, batch=32, queries=None):
    """Scores of every record of every item (lists aligned with item["records"]); no gradient."""
    import torch
    out = []
    scorer.eval()
    with torch.inference_mode():
        for start in range(0, len(items), batch):
            part = items[start:start + batch]
            docs = [r["text"] for it in part for r in it["records"]]
            owner = [i for i, it in enumerate(part) for _ in it["records"]]
            qs = [it["query"] for it in part] if queries is None else queries[start:start + batch]
            flat = []
            for a in range(0, len(docs), 4 * batch):  # long files: the records of one batch in pieces
                flat += scorer(qs, docs[a:a + 4 * batch], owner[a:a + 4 * batch]).float().cpu().tolist()
            it_scores = iter(flat)
            out += [[next(it_scores) for _ in it["records"]] for it in part]
    return out


# --- training ---------------------------------------------------------------------------------------

def trim(it, k, rng):
    """`it` with at most k records for a training step: the excluded ones and the one that applies first, then a
    random draw of the rest (long histories would otherwise set the memory of a step)."""
    if not k or len(it["records"]) <= k:
        return it
    must = [r["id"] for r in it["records"] if not r["usable"] or r["applies"]][:k]
    rest = [r["id"] for r in it["records"] if r["usable"] and not r["applies"]]
    keep = set(must) | set(rng.sample(rest, min(len(rest), k - len(must))))
    return dict(it, records=[r for r in it["records"] if r["id"] in keep])


def preference(pos, neg, ref_pos, ref_neg, beta):
    import torch
    return -torch.nn.functional.logsigmoid(beta * ((pos - neg) - (ref_pos - ref_neg))).mean()


def batch_loss(scorer, part, args, reference, stays):
    """The loss of a batch of items (see the module text); `reference`: {item id: {record id: frozen initial score}}."""
    import torch
    F = torch.nn.functional
    docs = [r["text"] for it in part for r in it["records"]]
    owner = [i for i, it in enumerate(part) for _ in it["records"]]
    s = scorer([it["query"] for it in part], docs, owner)
    sharp = 1 / args.temperature if scorer.kind == "bi" else 1.0  # a cosine is sharpened as in contrastive training
    dev = s.device
    usable = torch.tensor([float(r["usable"]) for it in part for r in it["records"]], device=dev)
    ref = torch.tensor([reference[it["id"]][r["id"]] for it in part for r in it["records"]], device=dev) if reference else None
    own = torch.tensor(owner, device=dev)
    same = own[:, None] == own[None, :]
    logs = {}
    if args.loss == "trpo":  # the record that applies against the other records of its file
        applies = torch.tensor([bool(r["applies"]) for it in part for r in it["records"]], device=dev)
        loss_ce, loss_pref, n = 0.0, 0.0, 0
        for i, it in enumerate(part):
            mine = own == i
            if not applies[mine].any() or applies[mine].all():
                continue
            logits = s[mine] * sharp
            loss_ce = loss_ce + -(torch.logsumexp(logits[applies[mine]], 0) - torch.logsumexp(logits, 0))
            w, l_ = s[mine][applies[mine]], s[mine][~applies[mine]]
            rw, rl = ref[mine][applies[mine]], ref[mine][~applies[mine]]
            loss_pref = loss_pref + preference((w[:, None] * sharp).expand(-1, len(l_)), (l_[None, :] * sharp).expand(len(w), -1),
                                               (rw[:, None] * sharp).expand(-1, len(rl)), (rl[None, :] * sharp).expand(len(rw), -1), args.beta)
            n += 1
        if not n:
            return None, logs
        logs["ce"], logs["pref"] = loss_ce.item() / n, loss_pref.item() / n
        return (args.lam * loss_ce + (1 - args.lam) * loss_pref) / n, logs
    loss = F.binary_cross_entropy_with_logits(scorer.logit(s), usable)
    logs["bce"] = loss.item()
    if args.loss == "bce+pref":
        pair = same & (usable[:, None] == 1) & (usable[None, :] == 0)  # (usable, excluded) pairs of one file
        if pair.any():
            a, b = pair.nonzero(as_tuple=True)
            extra = preference(s[a] * sharp, s[b] * sharp, ref[a] * sharp, ref[b] * sharp, args.beta)
            logs["pref"] = extra.item()
            loss = loss + args.weight * extra
    if args.loss == "bce+cons":
        keep = [i for i, it in enumerate(part) if stays.get(it["id"])]
        if keep:
            index = {i: k for k, i in enumerate(keep)}
            rows = [j for j, o in enumerate(owner) if o in index]
            moved = scorer([stays[part[i]["id"]] for i in keep], [docs[j] for j in rows], [index[owner[j]] for j in rows])
            extra = F.mse_loss(scorer.logit(moved), scorer.logit(s[torch.tensor(rows, device=dev)]))
            logs["cons"] = extra.item()
            loss = loss + args.weight * extra
    return loss, logs


def train(args):
    import torch
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    items = load(args.train, args.real, args.limit, args.seed)
    dev = load(args.dev, args.real, args.dev_limit, args.seed)
    scorer = build(args)
    reference = None
    if args.loss in ("trpo", "bce+pref"):
        reference = {it["id"]: {r["id"]: x for r, x in zip(it["records"], sc, strict=True)}
                     for it, sc in zip(items, score(scorer, items, args.batch), strict=True)}
    stays = {}
    if args.loss == "bce+cons":
        cases = {i: c for split in args.train for i, c in R.load_inputs(split, args.real).items()}
        rng = Random(f"admit/{args.seed}/stay")
        stays = {it["id"]: stay_query(cases[it["id"]], rng) for it in items}
    calibrate(scorer, items, args.batch)
    params = [p for p in scorer.parameters() if p.requires_grad]
    slow = [p for n, p in scorer.named_parameters() if p.requires_grad and n.startswith("encoder.")]
    fast = [p for n, p in scorer.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": slow, "lr": args.lr, "weight_decay": 0.01},
                             {"params": fast, "lr": args.head_lr, "weight_decay": 0.0}])
    steps = math.ceil(len(items) / args.batch) * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / max(1, args.warmup)) * max(0.0, 1 - k / steps))
    amp = torch.cuda.is_available()
    rng, step, log, best = Random(f"admit/{args.seed}/order"), 0, [], None
    for epoch in range(args.epochs):
        order = list(range(len(items)))
        rng.shuffle(order)
        scorer.train()
        seen = defaultdict(list)
        for start in range(0, len(order), args.batch):
            part = [trim(items[i], args.max_records, rng) for i in order[start:start + args.batch]]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss, logs = batch_loss(scorer, part, args, reference, stays)
            if loss is not None:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                seen["loss"].append(loss.item())
                for k, v in logs.items():
                    seen[k].append(v)
            sched.step()
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        scores = score(scorer, dev, args.batch)
        threshold = best_threshold(dev, scores)
        m = summarize(dev, scores, threshold)
        row = {"epoch": epoch + 1, "step": step, **{k: sum(v) / len(v) for k, v in seen.items()},
               "dev_exact": m["exact"], "dev_auroc": m["auroc"], "dev_top1": m["top1"], "threshold": threshold}
        log.append(row)
        print(json.dumps(row), flush=True)
        if best is None or (m["exact"], m["auroc"] or 0) > best[0]:
            best = ((m["exact"], m["auroc"] or 0), epoch + 1)
            torch.save({k: v for k, v in scorer.state_dict().items()
                        if not args.lora or "lora" in k or not k.startswith("encoder.model")}, args.output / "scorer.pt")
            config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "func"}
            (args.output / "config.json").write_text(json.dumps({**config, "threshold": threshold, "epoch": epoch + 1,
                                                                "dev": m, "items": len(items)}, indent=1) + "\n")
        if args.max_steps and step >= args.max_steps:
            break
    (args.output / "log.json").write_text(json.dumps(log, indent=1) + "\n")
    return log


# --- evaluation -------------------------------------------------------------------------------------

def restore(args):
    """The scorer and threshold of a trained run folder, or a frozen encoder scored by cosine (no threshold)."""
    import torch
    if not args.scorer:
        return build(args), None
    config = json.loads((args.scorer / "config.json").read_text())
    for k in ("encoder", "kind", "pooling", "max_length", "lora", "revision", "query_prefix", "doc_prefix"):
        setattr(args, k, config[k])
    scorer = build(args)
    scorer.load_state_dict(torch.load(args.scorer / "scorer.pt", map_location="cpu"), strict=False)
    return scorer, config["threshold"]


def evaluate(args):
    args.output.mkdir(parents=True, exist_ok=True)
    scorer, threshold = restore(args)
    if threshold is None and args.dev:  # a frozen encoder: the threshold from dev, when a dev split is given
        dev = load(args.dev, args.real, args.dev_limit, args.seed)
        threshold = best_threshold(dev, score(scorer, dev, args.batch))
    report = {"encoder": args.encoder, "kind": args.kind, "scorer": str(args.scorer) if args.scorer else None,
              "threshold": threshold, "splits": {}}
    for split in args.splits:
        items = load([split], args.real, args.limit, args.seed)
        scores = score(scorer, items, args.batch)
        report["splits"][split] = summarize(items, scores, threshold)
        with (args.output / f"scores-{split}.jsonl").open("w", encoding="utf-8") as f:
            for it, sc in zip(items, scores, strict=True):
                f.write(json.dumps({"id": it["id"], "scores": [round(s, 5) for s in sc], "usable": [r["usable"] for r in it["records"]],
                                    "gap": [r["gap"] for r in it["records"]]}) + "\n")
        if threshold is not None:  # the excluded lists, for evaluate --mode view-file
            with (args.output / f"scope-{split}.jsonl").open("w", encoding="utf-8") as f:
                for it, sc in zip(items, scores, strict=True):
                    f.write(json.dumps({"id": it["id"], "late": late_list(it, sc, threshold)}) + "\n")
        m = report["splits"][split]
        print(split, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k != "score_by_gap"}, flush=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def table(folders):
    """A markdown table of report.json files: one row per run and split."""
    pct = lambda v: "" if v is None else f"{100 * v:.1f}"  # noqa: E731
    lines = ["| run | split | cases | AUROC | AUROC within file | boundary pair | top-1 | set exact | (nothing excluded) | precision | recall |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for folder in folders:
        report = json.loads((Path(folder) / "report.json").read_text())
        for split, m in report["splits"].items():
            name = Path(folder).parent.name if Path(folder).name == "eval" else Path(folder).name
            lines.append(f"| {name} | {split} | {m['cases']} | {pct(m['auroc'])} | {pct(m['auroc_within_file'])} | "
                         f"{pct(m['boundary_pair'])} | {pct(m['top1'])} | {pct(m.get('exact'))} | {pct(m.get('exact_if_nothing_excluded'))} | "
                         f"{pct(m.get('precision'))} | {pct(m.get('recall'))} |")
    return "\n".join(lines)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name, func in (("train", train), ("eval", evaluate)):
        s = sub.add_parser(name)
        s.set_defaults(func=func)
        s.add_argument("--encoder", default="tiny", help="a Hugging Face encoder id, or tiny (tests)")
        s.add_argument("--revision")
        s.add_argument("--kind", choices=("bi", "cross"), default="bi")
        s.add_argument("--pooling", choices=("mean", "cls", "last"), help="default: the encoder's preset, else mean")
        s.add_argument("--max-length", type=int, default=384)
        s.add_argument("--lora", type=int, default=0, help="LoRA rank (0: train every weight)")
        s.add_argument("--query-prefix", help="default: the encoder's preset, else none")
        s.add_argument("--doc-prefix")
        s.add_argument("--real", type=Path, default=Path("data/processed/real"))
        s.add_argument("--dev", nargs="*", default=[])
        s.add_argument("--dev-limit", type=int, default=1000)
        s.add_argument("--limit", type=int, help="cases per split (a fixed random draw)")
        s.add_argument("--batch", type=int, default=16)
        s.add_argument("--seed", type=int, default=777)
        s.add_argument("--output", type=Path, required=True)
    t, e = sub.choices["train"], sub.choices["eval"]
    t.add_argument("--train", nargs="+", required=True)
    t.add_argument("--loss", choices=LOSSES, default="bce")
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--head-lr", type=float, default=1e-3, help="learning rate of the scale, offset and head")
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--max-steps", type=int)
    t.add_argument("--max-records", type=int, default=8, help="records of a file in one training step (0: all)")
    t.add_argument("--lam", type=float, default=0.925, help="trpo: weight of InfoNCE (TPOUR: 0.925)")
    t.add_argument("--beta", type=float, default=0.3, help="preference sharpness")
    t.add_argument("--temperature", type=float, default=0.05)
    t.add_argument("--weight", type=float, default=1.0, help="weight of the added term (bce+pref, bce+cons)")
    e.add_argument("--splits", nargs="+", required=True)
    e.add_argument("--scorer", type=Path, help="a trained run folder (default: the frozen encoder, cosine)")
    r = sub.add_parser("report")
    r.add_argument("folders", nargs="+")
    r.set_defaults(func=lambda a: print(table(a.folders)))
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    return args.func(args)


if __name__ == "__main__":
    main()

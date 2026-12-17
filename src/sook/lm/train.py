"""LoRA training on SOOK-JTD with the compared objectives, including the proposed SIR.

  python -m sook.lm.train --condition cad --seed 777 --rank 17 --output RUNS/cad-r17-s777
  python -m sook.lm.train --condition dpo --seed 777 --init RUNS/cad-r17-s777 --output RUNS/dpo-s777
  python -m sook.lm.train --condition sir --seed 777 --init RUNS/cad-r16-s777 --output RUNS/sir-s777
  python -m sook.lm.train --match-rank 16 [--model Qwen/Qwen3-8B]    # LoRA rank matching the impact head

Stage 1 (from the base model): `sft0` (B0: v2 originals and one factorial cell per family) and `cad`
(B1: every case, i.e. counterfactually augmented data). Stage 2 starts from a stage-1 adapter (`--init`),
which is also the frozen reference of the preference terms; reference log-probabilities are computed once
with it and cached in the init folder (`ref-<target>.pt`).

Stage 2, one pair of worlds (x, x') per micro-step, NLL on both worlds' gold answers in every condition:
  cad+      NLL only (compute control)
  dpo       + per-world DPO (the twin's answer as the rejected answer in each world; pivotal pairs)
  twinpo    + TwinPO (one sigmoid over both worlds' margins)
  twinipo   + TwinIPO
  grpo      sampled answers rewarded by output accuracy (no pairs; G samples per prompt)
  grpo-tempo  grpo with the two-mode reward of TEMPO (Zhang and Stadie, NeurIPS 2026, Eq. 2-4): if any sample
            of a group leaks, every sample is rewarded exp(-0.5 * leaked outputs); else the grpo reward
  sir       Selective Impact Revision (proposed):
            - impact text: the target starts with the impact sets (what each usable correction and the
              cutoff change), then the answer
            - impact head: an MLP on the last hidden state at each output's key predicts
              [changed by a correction, changed by the cutoff]
            - revise: per-world DPO on the outputs the intervention changes (pivotal pairs)
            - preserve: per-world DPO against a shortcut baseline's answer that is wrong only on outputs
              the intervention leaves unchanged (also on null pairs, where the baselines get no contrast)
  sir-head / sir-text / sir-pres / sir-rev   ablations without the head / impact text / preserve / revise

Calibrated failure repair (CFR, docs/38). Stage 2 from cad (needs <init>/drafts-train.jsonl, the init
model's own samples from `python -m sook.lm.drafts`); one pair per micro-step, both worlds:
  conf       draft NLL with the confidence block (targets (c + 1) / (K + 2) from the own samples)
  repair     draft NLL (answer only) + repair NLL on a corrupted draft with every output flagged
  cfr-sup    draft NLL with confidence + repair NLL on a corrupted draft with sampled flags; unflagged
             corrupted outputs (confident errors) weigh 1 + gamma
  cfr-nopen  cfr-sup with gamma = 0          cfr-noown  cfr-sup without own samples in the corruption
Stage 3 (RLCR, GRPO on sampled drafts, reward mean over outputs of 1[right] - (q - 1[right])^2):
  cfr        from cfr-sup                    rlcr-only  from conf

Parameter parity: SIR's LoRA rank plus its head match the baselines' rank (`--match-rank`); conditions
with the head start from a stage-1 adapter of the smaller rank. Every run writes adapter/, head.pt (SIR),
train_state.json, optimizer.pt and training.jsonl, and resumes from them.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from random import Random

from sook.lm.data import render
from sook.tracking import progress, tracking

MODEL = "Qwen/Qwen3-8B"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
HEAD_WIDTH = 256
CONDITIONS = {
    "sft0": dict(stage=1, examples="one_per_family", target="answer"),
    "cad": dict(stage=1, examples="all", target="answer"),
    "cad+": dict(stage=2, objective="nll", target="answer"),
    # cad+ with as many units and optimizer steps as view-cut-bal (2,400 = 1,600 pairs + 800 scope rows): the
    # compute control for "the gain is more training" (docs/39 P4, docs/44 3.6)
    "cad++": dict(stage=2, objective="nll", target="answer", max_pairs=2400),
    "dpo": dict(stage=2, objective="dpo", target="answer"),
    "twinpo": dict(stage=2, objective="twinpo", target="answer"),
    "twinipo": dict(stage=2, objective="twinipo", target="answer"),
    "grpo": dict(stage=2, objective="grpo", target="answer"),
    # TEMPO-style: the same sampled prompts as grpo (its stream); only the reward gate differs. Leaks are
    # counted exactly by the resolver (no LLM judge), which favours this baseline (docs/47)
    "grpo-tempo": dict(stage=2, objective="grpo", target="answer", gate="tempo", stream="grpo"),
    "sir": dict(stage=2, objective="sir", target="impact", head=True, revise=True, preserve=True),
    "sir-head": dict(stage=2, objective="sir", target="impact", head=False, revise=True, preserve=True),
    "sir-text": dict(stage=2, objective="sir", target="answer", head=True, revise=True, preserve=True),
    "sir-pres": dict(stage=2, objective="sir", target="impact", head=True, revise=True, preserve=False),
    "sir-rev": dict(stage=2, objective="sir", target="impact", head=True, revise=False, preserve=True),
    # calibrated failure repair (docs/38); `infer` tells sook.lm.evaluate how to decode
    "conf": dict(stage=2, objective="cfr", target="answer", confidence=True, repair=False, infer="confidence"),
    "repair": dict(stage=2, objective="cfr", target="answer", confidence=False, repair=True, flags="all", own=True,
                   gamma=0.0, infer="repair"),
    "cfr-sup": dict(stage=2, objective="cfr", target="answer", confidence=True, repair=True, flags="sampled", own=True,
                    gamma=1.0, infer="selective"),
    "cfr-nopen": dict(stage=2, objective="cfr", target="answer", confidence=True, repair=True, flags="sampled",
                      own=True, gamma=0.0, infer="selective"),
    "cfr-noown": dict(stage=2, objective="cfr", target="answer", confidence=True, repair=True, flags="sampled",
                      own=False, gamma=1.0, infer="selective"),
    "cfr": dict(stage=3, objective="rlcr", target="answer", infer="selective"),
    # scope, then answer (docs/44): list the records the cutoff excludes, answer the case rewritten without them
    # Critique fine-tuning in the style of TCFT (sook.lm.critique): per world, the critique of a candidate answer
    # (gold, or the answer with the cutoff ignored); the tuned model answers directly. Same pairs and order as
    # cad+. tcft-mix keeps the answer NLL beside the critique, so the output format is still trained.
    "tcft": dict(stage=2, objective="critique", target="answer", answer=False, stream="cad+"),
    "tcft-mix": dict(stage=2, objective="critique", target="answer", answer=True, stream="cad+"),
    "view": dict(stage=2, objective="view", target="answer", infer="view", keep_cutoff=False),
    "view-cut": dict(stage=2, objective="view", target="answer", infer="view", keep_cutoff=True),  # cutoff line kept
    # view-cut plus scope-only rows over every v2 training world with a cutoff (two passes): in the sampled pairs
    # v2 gives 13% of the scope rows, and its scope (0-8 records, rule versions) is the part view-cut-s777
    # missed (docs/44 3.4). Same pair order as view-cut (its stream), so the extra rows are the only change.
    "view-cut-bal": dict(stage=2, objective="view", target="answer", infer="view", keep_cutoff=True,
                         scope_extra=("v2", 2), stream="view-cut"),
    # view-cut-bal with the scope written as a rule (docs/52): the limit the constraint sets, from which a program
    # derives the records to remove. Same pairs, order and scope rows; only the scope prompt and target differ.
    "view-rule": dict(stage=2, objective="view", target="answer", infer="view-rule", keep_cutoff=True, scope="rule",
                      scope_extra=("v2", 2), stream="view-cut"),
    "rlcr-only": dict(stage=3, objective="rlcr", target="answer", infer="confidence"),
}
SAMPLED = ("grpo", "rlcr")  # objectives trained on sampled answers, one example per unit


# --- texts ----------------------------------------------------------------------------------------

def _value(v):
    return tuple(v) if isinstance(v, list) else v


def response(ex, target, override=None, confidence=None):
    """The target text of an example: the answer (or impact then answer) with `override`'s outputs, and
    with `confidence` ({output: q}) after the answer when given."""
    override = override or {}
    versions = {r: override.get(r, v) for r, v in ex["answer"]["versions"].items()}
    decisions = {}
    for d, v in ex["answer"]["decisions"].items():
        label, amount = _value(override.get(d, (v["label"], v["amount"])))
        decisions[d] = {"label": label, "amount": amount}
    body = {"versions": versions, "decisions": decisions}
    if confidence is not None:
        body["confidence"] = {f: confidence[f] for f in ex["fields"]}
    return render({"impact": ex["impact"], **body} if target == "impact" else body)


def twin_override(ex, other, change):
    """World `ex`'s answer with the changed outputs taken from the twin world."""
    return {f: _value(other["gold"][f]) for f in change}


def preserve_override(ex, negative, stay):
    """A shortcut's wrong values restricted to outputs the pair leaves unchanged, or None."""
    wrong = {f: _value(v) for f, v in negative["outputs"].items() if f in stay}
    return wrong or None


def key_positions(text, ids_offsets, fields):
    """Token index (within the response) of each output's key `"R1": ` / `"D1": `, in `fields` order."""
    out = []
    for f in fields:
        at = text.find(f'"{f}": ')
        if at < 0:
            raise ValueError(f"{f} not in response")
        colon = at + len(f) + 2
        idx = next((i for i, (s, e) in enumerate(ids_offsets) if s <= colon < e), None)
        if idx is None:
            idx = max(i for i, (s, e) in enumerate(ids_offsets) if e <= colon + 1)
        out.append(idx)
    return out


# --- model ----------------------------------------------------------------------------------------

def lora_params_per_rank(config):
    """Trainable LoRA parameters per unit of rank over TARGETS (r * (in + out) per module)."""
    h, inter, layers = config.hidden_size, config.intermediate_size, config.num_hidden_layers
    head_dim = getattr(config, "head_dim", None) or h // config.num_attention_heads
    q, kv = config.num_attention_heads * head_dim, config.num_key_value_heads * head_dim
    per_layer = (h + q) + 2 * (h + kv) + (q + h) + 2 * (h + inter) + (inter + h)
    return per_layer * layers


def head_params(hidden):
    return hidden * HEAD_WIDTH + HEAD_WIDTH + HEAD_WIDTH * 2 + 2


def match_rank(config, rank):
    """The smallest rank whose LoRA alone has at least as many parameters as `rank` plus the head."""
    per = lora_params_per_rank(config)
    return math.ceil((per * rank + head_params(config.hidden_size)) / per)


def make_head(hidden):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(hidden, HEAD_WIDTH), torch.nn.GELU(), torch.nn.Linear(HEAD_WIDTH, 2))


@dataclass
class Batch:
    ids: object
    mask: object
    positions: object
    labels: object
    keep: int
    starts: list


def collate(tokenizer, rows, device):
    """Left-padded batch of (prompt ids, response ids) rows; labels score the response only."""
    import torch
    width = max(len(p) + len(r) for p, r in rows)
    keep = max(len(r) for _, r in rows) + 1
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids, mask, labels, starts = [], [], [], []
    for p, r in rows:
        n = width - len(p) - len(r)
        ids.append([pad] * n + p + r)
        mask.append([0] * n + [1] * (len(p) + len(r)))
        labels.append([-100] * (n + len(p)) + r)
        starts.append(n + len(p))
    ids = torch.tensor(ids, device=device)
    mask = torch.tensor(mask, device=device)
    return Batch(ids, mask, (mask.cumsum(-1) - 1).clamp_min(0), torch.tensor(labels, device=device), keep, starts)


class Encoder:
    """Chat-rendered prompt ids (cached) and response ids with character offsets."""

    def __init__(self, tokenizer, max_prompt=6144):
        self.tok, self.max_prompt, self.cache = tokenizer, max_prompt, {}

    def prompt(self, text, cache=True):
        if not cache:
            return self._encode(text)
        if text not in self.cache:
            self.cache[text] = self._encode(text)
        return self.cache[text]

    def _encode(self, text):
        rendered = self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
        ids = self.tok(rendered, add_special_tokens=False)["input_ids"]
        if len(ids) > self.max_prompt:  # keep the instructions and the end of the case
            head = self.max_prompt // 4
            ids = ids[:head] + ids[len(ids) - (self.max_prompt - head):]
        return ids

    def response(self, text):
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return enc["input_ids"] + [self.tok.eos_token_id], enc["offset_mapping"]


def forward(model, batch, hidden=False):
    out = model(input_ids=batch.ids, attention_mask=batch.mask, position_ids=batch.positions, use_cache=False,
                logits_to_keep=batch.keep, output_hidden_states=hidden)
    return out.logits, (out.hidden_states[-1] if hidden else None)


def logps(model, enc, rows, device, hidden=False, cached=None):
    """Sequence log-probabilities of (prompt text, response text) rows sharing one forward pass;
    `cached[i]` False encodes row i's prompt without caching it (one-off repair prompts)."""
    from sook.lm.objectives import seq_logp
    cached = cached or [True] * len(rows)
    ids = [(enc.prompt(p, c), enc.response(r)[0]) for (p, r), c in zip(rows, cached, strict=True)]
    batch = collate(enc.tok, ids, device)
    logits, states = forward(model, batch, hidden)
    return seq_logp(logits, batch.labels[:, -batch.keep:]), logits, batch, states


# --- data -----------------------------------------------------------------------------------------

def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def reference_items(cfg, pairs, ex):
    """(example id, response text) whose frozen-reference log-probability a stage-2 condition needs."""
    target, objective = cfg["target"], cfg.get("objective")
    need = set()
    for p in pairs:
        a, b = ex[p["a"]], ex[p["b"]]
        if p["change"] and (objective in ("dpo", "twinpo", "twinipo") or (objective == "sir" and cfg["revise"])):
            for w, o in ((a, b), (b, a)):
                need.add((w["id"], response(w, target)))
                need.add((w["id"], response(w, target, twin_override(w, o, p["change"]))))
        if objective == "sir" and cfg["preserve"]:
            for w in (a, b):
                for neg in w["negatives"]:
                    over = preserve_override(w, neg, p["stay"])
                    if over:
                        need.add((w["id"], response(w, target)))
                        need.add((w["id"], response(w, target, over)))
    return sorted(need)


def reference(model, enc, items, ex, path, device, batch=4):
    """{sha(id + response): log-prob} under the current (stage-1) weights, cached at `path`."""
    import torch
    found = torch.load(path) if path.exists() else {}
    todo = [(i, r) for i, r in items if sha(i + r) not in found]
    if todo:
        model.eval()
        with torch.inference_mode(), progress(len(todo), "reference", "seq") as bar:
            todo.sort(key=lambda x: len(ex[x[0]]["prompt"]))
            for s in range(0, len(todo), batch):
                chunk = todo[s:s + batch]
                lp, *_ = logps(model, enc, [(ex[i]["prompt"], r) for i, r in chunk], device)
                for (i, r), v in zip(chunk, lp.tolist(), strict=True):
                    found[sha(i + r)] = v
                if bar is not None:
                    bar.update(len(chunk))
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(found, path)
    return found


# --- training -------------------------------------------------------------------------------------

def load(args, cfg, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16)
    model.to(device)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    start = args.output / "adapter" if (args.output / "adapter").exists() else args.init / "adapter" if args.init else None
    if start:
        model = PeftModel.from_pretrained(model, start, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                                 target_modules=list(TARGETS), task_type="CAUSAL_LM"))
    head = None
    if cfg.get("head"):
        head = make_head(model.config.hidden_size).to(device)
        if (args.output / "head.pt").exists():
            head.load_state_dict(torch.load(args.output / "head.pt"))
    return tok, model, head


def schedule(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def stage1_units(cfg, examples, rng, epochs):
    keep = [e for e in examples if cfg["examples"] == "all" or e["one_per_family"]]
    units = []
    for _ in range(epochs):
        order = list(keep)
        rng.shuffle(order)
        units += [("nll", e["id"]) for e in order]
    return units


def stage2_units(cfg, pairs, examples, rng, epochs):
    """Units of stage 2 and 3: one sampled example (grpo, rlcr) or one pair of worlds (the rest)."""
    if cfg["objective"] in SAMPLED:
        ids = sorted({p[k] for p in pairs for k in ("a", "b")})
        units = []
        for _ in range(epochs):
            rng.shuffle(ids)
            units += [(cfg["objective"], i) for i in ids]
        return units
    kind = "cfr" if cfg["objective"] == "cfr" else "pair"
    units = []
    for _ in range(epochs):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        units += [(kind, i) for i in order]
    return units


SCOPE_WORLDS = 400  # v2 training worlds with a cutoff in the synthetic training set


def with_scope_rows(units, inputs, source, passes, rng, keep=None):
    """`units` with scope-only units for every `source` world with a cutoff (`passes` times each), put at random
    positions; the given units keep their order. `keep`: the training example ids (default: every input). When
    the training set has fewer than SCOPE_WORLDS such worlds (real or mixed data), other worlds with a cutoff
    fill up to that number, so every data condition gets the same number of scope rows."""
    from sook.lm import view as V
    cut = sorted(i for i, d in inputs.items() if (keep is None or i in keep) and V.cutoff(d) is not None)
    ids = [i for i in cut if i.startswith(source + ":")]
    if keep is not None and len(ids) < SCOPE_WORLDS:
        rest = [i for i in cut if not i.startswith(source + ":")]
        ids = sorted(ids + Random(f"scope-fill/{len(ids)}/{len(rest)}").sample(rest, min(SCOPE_WORLDS - len(ids), len(rest))))
    extra = [("scope", i) for _ in range(passes) for i in ids]
    rng.shuffle(extra)
    at = set(rng.sample(range(len(units) + len(extra)), len(extra)))
    given, added = iter(units), iter(extra)
    return [next(added) if k in at else next(given) for k in range(len(units) + len(extra))]


def reward(ex, text):
    """Output accuracy of a sampled answer: fraction of outputs right + 1 if all are, -1 if unparsed."""
    from evaluation.jtd_llm import answer, last_json
    obj = last_json(text)
    if obj is None:
        return -1.0
    pred = answer(obj)
    got = {**pred["versions"], **{d: (v.get("label"), v.get("amount")) for d, v in pred["decisions"].items()}}
    hits = [got.get(f) == _value(v) for f, v in ex["gold"].items()]
    return sum(hits) / len(hits) + float(all(hits))


def cfr_loss(cfg, args, model, enc, p, a, b, drafts, rng, device, log):
    """CFR stage 2 (docs/38): per world, the draft NLL (with the confidence block when the condition has
    one) and the weighted repair NLL on a corrupted draft; failure answers only enter as input."""
    import torch
    from sook.lm import cfr as C
    from sook.lm import objectives as O
    total = 0.0
    for w, o in ((a, b), (b, a)):
        rec = drafts.get(w["id"])
        rows = [(w["prompt"], response(w, "answer", confidence=rec["confidence"] if cfg["confidence"] else None))]
        heavy = []
        if cfg["repair"]:
            twin = {f: o["gold"][f] for f in p["change"]} if p["change"] else None
            values, corrupted, masked, _ = C.corrupt(w, C.library(w, rec, twin, own=cfg["own"]), rng)
            flags = C.training_flags(w, corrupted, masked, rng, everything=cfg["flags"] == "all")
            heavy = [f for f in w["fields"] if f in corrupted and f not in flags]
            rows.append((C.repair_prompt(w, values, flags), response(w, "answer")))
            log["corrupted"].append(len(corrupted) / len(w["fields"]))
            log["flagged"].append(len(flags) / len(w["fields"]))
            log["unflagged_wrong"].append(len(heavy) / len(w["fields"]))
        _, logits, batch, _ = logps(model, enc, rows, device, cached=[True, False][:len(rows)])
        labels = batch.labels[:, -batch.keep:]
        draft = O.nll(logits[:1], labels[:1])
        total = total + draft / 2
        # log the gold-answer NLL apart from the confidence block, so it compares with the other conditions
        text = rows[0][1]
        cut = text.find(', "confidence"')
        if cut < 0:
            log["nll"].append(draft.item())
        else:
            ids, offsets = enc.response(text)
            n_answer = sum(end <= cut for _, end in offsets)
            answer_only = labels[:1].clone()
            answer_only[0, labels.shape[1] - len(ids) + n_answer:] = -100
            confidence_only = labels[:1].clone()
            confidence_only[0, :labels.shape[1] - len(ids) + n_answer] = -100
            with torch.no_grad():
                log["nll"].append(O.nll(logits[:1], answer_only).item())
                log["nll_conf"].append(O.nll(logits[:1], confidence_only).item())
        if cfg["repair"]:
            weights = torch.ones(labels.shape, device=device)
            if heavy and cfg["gamma"]:
                text = rows[1][1]
                _, offsets = enc.response(text)
                tw = C.token_weights(offsets, C.value_spans(text, heavy), cfg["gamma"]) + [1.0]  # + EOS
                weights[1, -len(tw):] = torch.tensor(tw, device=device)
            rep = O.weighted_nll(logits[1:], labels[1:], weights[1:])
            total = total + rep / 2
            log["repair"].append(rep.item())
    return total


def leak_count(text, leak):
    """Outputs of a sampled answer that take the value they have only with records after the cutoff; None when
    the answer does not parse."""
    from evaluation.jtd_llm import answer, last_json
    obj = last_json(text)
    if obj is None:
        return None
    pred = answer(obj)
    got = {**pred["versions"], **{d: (v.get("label"), v.get("amount")) for d, v in pred["decisions"].items()}}
    return sum(got.get(f) == _value(v) for f, v in leak.items())


def tempo_rewards(counts, perf):
    """TEMPO's mode gate over one group: leakage mode if any sample leaks (reward exp(-0.5 n), 0 for an unparsed
    sample), else performance mode (the given task rewards)."""
    if not any(counts):
        return list(perf)
    return [0.0 if n is None else math.exp(-0.5 * n) for n in counts]


def view_loss(model, enc, a, b, inputs, device, log, keep_cutoff=False, style="list"):
    """Scope-then-answer NLL of a pair: per world with a cutoff, the scope list and the answer on the case
    rewritten as known (the gold rewrite); per world without one, the answer on the usual prompt."""
    from sook.lm import objectives as O
    from sook.lm import view as V
    total = 0.0
    for w in (a, b):
        data = inputs[w["id"]]
        rows = [(w["prompt"], response(w, "answer"))]
        if V.cutoff(data) is not None:
            rows = [(V.view_prompt(data, V.late_records(data), keep_cutoff=keep_cutoff), response(w, "answer")),
                    (V.scope_prompt(data, style=style), V.scope_target(data, style))]
        _, logits, batch, _ = logps(model, enc, rows, device)
        labels = batch.labels[:, -batch.keep:]
        for i, name in enumerate(("nll", "scope")[:len(rows)]):
            loss = O.nll(logits[i:i + 1], labels[i:i + 1])
            total = total + loss / 2
            log[name].append(loss.item())
    return total


def critique_loss(model, enc, a, b, inputs, device, log, rng, with_answer):
    """TCFT-style NLL of a pair: per world, the critique of one candidate answer (the gold answer, or, half the
    time where it differs, the answer with the cutoff ignored); `with_answer` adds the usual answer NLL. Every
    row weighs 1/2, as a world's answer does in cad+."""
    from sook.lm import critique as K
    from sook.lm import objectives as O
    total = 0.0
    for w in (a, b):
        data = inputs[w["id"]]
        from sook.lm import view as V
        over = V.leak_values(data)
        if rng.random() < 0.5:
            over = {}
        rows = [(K.critique_prompt(data, response(w, "answer", over)), K.critique_target(over))]
        if with_answer:
            rows.insert(0, (w["prompt"], response(w, "answer")))
        _, logits, batch, _ = logps(model, enc, rows, device)
        labels = batch.labels[:, -batch.keep:]
        for i, name in enumerate(("nll", "critique") if with_answer else ("critique",)):
            loss = O.nll(logits[i:i + 1], labels[i:i + 1])
            total = total + loss / 2
            log[name].append(loss.item())
    return total


def step_loss(unit, cfg, args, model, head, enc, ex, pairs, refs, rng, device, log, drafts=None, inputs=None):
    """Loss of one micro-step (the caller divides by the accumulation); None when it has no gradient."""
    import torch
    from sook.lm import objectives as O
    kind, ref_id = unit
    if cfg.get("objective") == "view" and kind == "scope":
        from sook.lm import view as V
        data = inputs[ref_id]
        style = cfg.get("scope", "list")
        _, logits, batch, _ = logps(model, enc, [(V.scope_prompt(data, style=style), V.scope_target(data, style))], device)
        loss = O.nll(logits, batch.labels[:, -batch.keep:])
        log["scope"].append(loss.item())
        return loss / 2  # the weight of a scope row in view_loss
    if cfg.get("objective") == "critique":
        p = pairs[ref_id]
        return critique_loss(model, enc, ex[p["a"]], ex[p["b"]], inputs, device, log, rng, cfg.get("answer", False))
    if cfg.get("objective") == "view":
        p = pairs[ref_id]
        return view_loss(model, enc, ex[p["a"]], ex[p["b"]], inputs, device, log, cfg.get("keep_cutoff", False),
                         cfg.get("scope", "list"))
    if kind == "cfr":
        p = pairs[ref_id]
        return cfr_loss(cfg, args, model, enc, p, ex[p["a"]], ex[p["b"]], drafts or {}, rng, device, log)
    target, beta = cfg["target"], args.beta
    if kind == "nll":
        e = ex[ref_id]
        _, logits, batch, _ = logps(model, enc, [(e["prompt"], response(e, target))], device)
        loss = O.nll(logits, batch.labels[:, -batch.keep:])
        log["nll"].append(loss.item())
        return loss
    if kind in SAMPLED:
        e = ex[ref_id]
        prompt = enc.prompt(e["prompt"])
        model.eval()
        with torch.no_grad():
            out = model.generate(input_ids=torch.tensor([prompt], device=device), do_sample=True, temperature=1.0,
                                 top_p=1.0, max_new_tokens=args.max_new_tokens, num_return_sequences=args.group,
                                 pad_token_id=enc.tok.pad_token_id, use_cache=True)
        model.train()
        samples = [s[len(prompt):].tolist() for s in out]
        samples = [s[:s.index(enc.tok.eos_token_id) + 1] if enc.tok.eos_token_id in s else s for s in samples]
        texts = enc.tok.batch_decode(samples, skip_special_tokens=True)
        if kind == "rlcr":
            from sook.lm.cfr import reward_rlcr, rlcr_terms
            rewards = torch.tensor([reward_rlcr(e, t) for t in texts], device=device)
            parsed = [x for x in (rlcr_terms(e, t) for t in texts) if x is not None]
            if parsed:
                log["acc"].append(sum(x[0] for x in parsed) / len(parsed))
                log["brier"].append(sum(x[1] for x in parsed) / len(parsed))
        else:
            values = [reward(e, t) for t in texts]
            if cfg.get("gate") == "tempo":
                from sook.lm import view as V
                counts = [leak_count(t, V.leak_values(inputs[e["id"]])) for t in texts]
                values = tempo_rewards(counts, values)
                log["leak"].append(sum(bool(n) for n in counts) / len(counts))
            rewards = torch.tensor(values, device=device)
        adv = O.group_advantages(rewards)
        log["reward"].append(rewards.mean().item())
        if not adv.abs().sum():
            return None
        batch = collate(enc.tok, [(prompt, s) for s in samples], device)
        logits, _ = forward(model, batch)
        return args.grpo_weight * O.grpo(logits, batch.labels[:, -batch.keep:], adv)
    p = pairs[ref_id]
    a, b = ex[p["a"]], ex[p["b"]]
    objective = cfg["objective"]
    contrast = bool(p["change"]) and (objective in ("dpo", "twinpo", "twinipo") or (objective == "sir" and cfg["revise"]))
    total, policy, texts = 0.0, {}, {}
    for name, w, o in (("x", a, b), ("x'", b, a)):
        chosen = response(w, target)
        rows = [(w["prompt"], chosen)]
        twin = neg = None
        if contrast:
            twin = len(rows)
            rows.append((w["prompt"], response(w, target, twin_override(w, o, p["change"]))))
        if objective == "sir" and cfg["preserve"]:
            options = [x for x in (preserve_override(w, n, p["stay"]) for n in w["negatives"]) if x]
            if options:
                neg = len(rows)
                rows.append((w["prompt"], response(w, target, rng.choice(options))))
        lp, logits, batch, states = logps(model, enc, rows, device, hidden=head is not None)
        labels = batch.labels[:, -batch.keep:]
        loss_nll = O.nll(logits[:1], labels[:1])
        total = total + loss_nll / 2
        log["nll"].append(loss_nll.item())
        if twin is not None:
            policy[name, "own"], policy[name, "twin"] = lp[0], lp[twin]
            texts[name] = (chosen, rows[twin][1])
        if neg is not None:
            ref_c = torch.tensor(refs[sha(w["id"] + chosen)], device=device)
            ref_r = torch.tensor(refs[sha(w["id"] + rows[neg][1])], device=device)
            pres = O.dpo(lp[0], lp[neg], ref_c, ref_r, beta)
            total = total + args.preserve_weight * pres / 2
            log["preserve"].append(pres.item())
        if head is not None:
            _, offsets = enc.response(chosen)
            positions = key_positions(chosen, offsets, w["fields"])
            h = states[0, [batch.starts[0] + i for i in positions]]
            target_labels = torch.tensor([w["labels"][f] for f in w["fields"]], device=device)
            bce = O.impact_bce(head(h.float()), target_labels)
            total = total + args.head_weight * bce / 2
            log["head"].append(bce.item())
    if policy:
        ref = lambda w, text: torch.tensor(refs[sha(w["id"] + text)], device=device)  # noqa: E731
        (ya, ra), (yb, rb) = texts["x"], texts["x'"]
        pol = {("x", "y"): policy["x", "own"], ("x", "y'"): policy["x", "twin"],
               ("x'", "y'"): policy["x'", "own"], ("x'", "y"): policy["x'", "twin"]}
        rf = {("x", "y"): ref(a, ya), ("x", "y'"): ref(a, ra), ("x'", "y'"): ref(b, yb), ("x'", "y"): ref(b, rb)}
        u1, u2 = O.twin_margins(pol, rf, beta)
        if objective in ("dpo", "sir"):
            pair_loss = O.per_world_dpo(u1, u2) / 2
        elif objective == "twinpo":
            pair_loss = O.twinpo(u1, u2)
        else:
            pair_loss = O.twinipo(u1, u2, beta, args.ipo_tau)
        total = total + args.pair_weight * pair_loss
        log["pair"].append(pair_loss.item())
        log["compensated"].append(float((u1 + u2).item() > 0 and min(u1.item(), u2.item()) < 0))
    return total


def train(args):
    import torch
    cfg = CONDITIONS[args.condition]
    if cfg["stage"] >= 2 and not args.init:
        raise SystemExit(f"{args.condition} starts from an earlier run: give --init <run folder>")
    device = args.device
    torch.manual_seed(args.seed)
    # CFR stage-2 conditions share one stream, so they see the same pair order and, as far as their
    # settings agree, the same corrupted drafts and flags (paired ablations)
    rng = Random(f"lm/{args.seed}/" + ("cfr" if cfg.get("objective") == "cfr" else cfg.get("stream", args.condition)))
    args.output.mkdir(parents=True, exist_ok=True)
    tok, model, head = load(args, cfg, device)
    enc = Encoder(tok, args.max_prompt)
    examples = read(args.data / "train.jsonl")
    ex = {e["id"]: e for e in examples}
    pairs = read(args.data / "pairs-train.jsonl")
    max_pairs = cfg.get("max_pairs", args.max_pairs)
    if max_pairs:
        pairs = Random(f"lm/{args.seed}/pairs").sample(pairs, min(max_pairs, len(pairs)))
    drafts, inputs = {}, None
    if cfg.get("objective") in ("view", "critique") or cfg.get("gate"):
        from sook.lm.view import load_inputs
        inputs = load_inputs("train", args.v2, args.factorial, args.real)
    if cfg.get("objective") == "cfr":
        path = args.init / "drafts-train.jsonl"
        if not path.exists():
            raise SystemExit(f"{args.condition} needs the init model's own samples: "
                             f"python -m sook.lm.drafts --adapter {args.init / 'adapter'}")
        drafts = {r["id"]: r for r in read(path)}
        missing = sorted({p[k] for p in pairs for k in ("a", "b")} - set(drafts))
        if missing:
            raise SystemExit(f"{path} lacks {len(missing)} training examples (e.g. {missing[0]}); finish the drafts")
    refs = {}
    if cfg.get("objective") in ("dpo", "twinpo", "twinipo", "sir"):
        if (args.output / "adapter").exists() and not (args.init / f"ref-{cfg['target']}.pt").exists():
            raise SystemExit("resuming without the cached reference: it must come from the --init weights")
        items = reference_items(cfg, pairs, ex)
        refs = reference(model, enc, items, ex, args.init / f"ref-{cfg['target']}.pt", device)
    units = (stage1_units(cfg, examples, rng, args.epochs) if cfg["stage"] == 1
             else stage2_units(cfg, pairs, ex, rng, args.epochs))
    if cfg.get("scope_extra"):
        units = with_scope_rows(units, inputs, *cfg["scope_extra"], Random(f"lm/{args.seed}/scope-extra"), keep=set(ex))
    if args.max_steps:
        units = units[:args.max_steps * args.accumulate]
    total = math.ceil(len(units) / args.accumulate)
    state_path = args.output / "train_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"step": 0}
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": params, "lr": args.lr}]
    if head is not None:
        groups.append({"params": list(head.parameters()), "lr": args.head_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    if (args.output / "optimizer.pt").exists():
        optimizer.load_state_dict(torch.load(args.output / "optimizer.pt"))
    base_lrs = [g["lr"] for g in groups]
    warmup = max(1, int(0.03 * total))
    config = {**vars(args), "data": str(args.data), "output": str(args.output), "init": str(args.init) if args.init else None,
              "objective": cfg, "units": len(units), "steps": total,
              "trainable": sum(p.numel() for p in params) + (sum(p.numel() for p in head.parameters()) if head else 0)}
    (args.output / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    print(f"{args.condition}: {len(units)} micro-steps, {total} optimizer steps, {config['trainable']:,} trainable "
          f"parameters, resuming at step {state['step']}", flush=True)
    model.train()
    with tracking(f"lm/{args.condition}/s{args.seed}", args.output, config, group="lm-train",
                  job_type=args.condition, id=f"lm-{args.condition}-s{args.seed}-{sha(str(args.output))[:8]}",
                  resume="allow") as wb, (args.output / "training.jsonl").open("a") as history, \
            progress(total - state["step"], args.condition, "step") as bar:
        for step in range(state["step"], total):
            for g, lr in zip(optimizer.param_groups, base_lrs, strict=True):
                g["lr"] = lr * schedule(step, total, warmup)
            log = {k: [] for k in ("nll", "pair", "preserve", "head", "reward", "leak", "compensated", "repair", "corrupted",
                                   "flagged", "unflagged_wrong", "acc", "brier", "nll_conf", "scope", "critique")}
            optimizer.zero_grad(set_to_none=True)
            for unit in units[step * args.accumulate:(step + 1) * args.accumulate]:
                loss = step_loss(unit, cfg, args, model, head, enc, ex, pairs, refs, rng, device, log, drafts, inputs)
                if loss is not None and torch.is_tensor(loss):
                    if not torch.isfinite(loss):
                        raise ValueError(f"non-finite loss at step {step}")
                    (loss / args.accumulate).backward()
            torch.nn.utils.clip_grad_norm_(params + (list(head.parameters()) if head else []), 1.0)
            optimizer.step()
            values = {"step": step + 1, "lr": optimizer.param_groups[0]["lr"],
                      **{k: sum(v) / len(v) for k, v in log.items() if v}}
            history.write(json.dumps(values) + "\n")
            history.flush()
            if wb is not None:
                wb.log({f"train/{k}": v for k, v in values.items()})
            if bar is not None:
                bar.set_postfix({k: f"{v:.3f}" for k, v in values.items()
                                 if k in ("nll", "pair", "preserve", "head", "reward", "repair", "brier", "scope", "critique", "leak")},
                                refresh=False)
                bar.update(1)
            if (step + 1) % args.save_every == 0 or step + 1 == total:
                save(args, model, head, optimizer, step + 1)
    (args.output / "done").write_text(json.dumps({"steps": total}) + "\n")


def save(args, model, head, optimizer, step):
    import torch
    model.save_pretrained(args.output / "adapter")
    if head is not None:
        torch.save(head.state_dict(), args.output / "head.pt")
    torch.save(optimizer.state_dict(), args.output / "optimizer.pt")
    (args.output / "train_state.json").write_text(json.dumps({"step": step}) + "\n")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--condition", choices=list(CONDITIONS))
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision")
    p.add_argument("--data", type=Path, default=Path("data/processed/lm"))
    p.add_argument("--v2", type=Path, default=Path("data/processed/jtd-v2"), help="case inputs (view)")
    p.add_argument("--factorial", type=Path, default=Path("data/processed/jtd-factorial"), help="case inputs (view)")
    p.add_argument("--real", type=Path, default=Path("data/processed/real"), help="SOOK-Real case inputs (view)")
    p.add_argument("--init", type=Path, help="run folder to start from (stage 2: a stage-1 run; stage 3: a stage-2 run)")
    p.add_argument("--output", type=Path)
    p.add_argument("--rank", type=int, default=16, help="LoRA rank of a stage-1 run")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--accumulate", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--ipo-tau", type=float, default=0.1)
    p.add_argument("--pair-weight", type=float, default=1.0)
    p.add_argument("--preserve-weight", type=float, default=1.0)
    p.add_argument("--head-weight", type=float, default=1.0)
    p.add_argument("--grpo-weight", type=float, default=1.0)
    p.add_argument("--group", type=int, default=4, help="GRPO samples per prompt")
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--max-pairs", type=int)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--max-prompt", type=int, default=6144)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    p.add_argument("--device", default="cuda")
    p.add_argument("--match-rank", type=int, help="print the LoRA rank matching this rank plus the impact head")
    args = p.parse_args(argv)
    if args.match_rank is None and (args.condition is None or args.output is None):
        p.error("--condition and --output are required")
    return args


def main(argv=None):
    args = parse(argv)
    if args.match_rank is not None:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(args.model, revision=args.revision)
        per = lora_params_per_rank(cfg)
        matched = match_rank(cfg, args.match_rank)
        print(json.dumps({"model": args.model, "rank_with_head": args.match_rank, "matched_rank": matched,
                          "lora_per_rank": per, "head": head_params(cfg.hidden_size),
                          "with_head_total": per * args.match_rank + head_params(cfg.hidden_size),
                          "matched_total": per * matched}))
        return
    if args.condition in ("sft0", "cad") and args.init:
        raise SystemExit("stage-1 conditions start from the base model; drop --init")
    train(args)


if __name__ == "__main__":
    main()

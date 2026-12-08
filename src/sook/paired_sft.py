"""Fit a Qwen3 LoRA selector on paired public snapshots and score held-out families."""
import argparse
import json
from pathlib import Path
from random import Random
from string import ascii_uppercase

from benchmarks.schema import read_episodes
from benchmarks.timelinegen.validator import validate_split
from evaluation.runner import evaluate_methods
from sook.tracking import advance, progress, tracking

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
ABSTAIN = "Z"
# Notice prompts state the Temporal Resolver's rule, which the field table otherwise implies.
POLICY = ("Rules: relative days count from a notice's posting day. A notice applies from its effective day "
          "through its last day, if it gives one. A notice for one shift applies only to questions about that "
          "shift and then wins over general notices. A correction replaces the notice it refers to. Among the "
          "notices that apply on the asked day, the latest effective day wins, then the latest posted; "
          "if notices tie with different values, answer Z. Drafts and unsigned proposals are not in force. "
          "A start given relative to an event counts only once a notice dates that event.")


def choice_prompt(records, query, text_only=False):
    """Map opaque record IDs to letters using only the observation available at query time.

    `text_only` (notice data, `-nl` sources) shows each record as its posting day and notice
    text; the structured fields are hidden there and must be read from the text.
    """
    visible = sorted((r for r in records if r.recorded_at <= query.known_at),
                     key=lambda r: r.memory_id)
    if len(visible) >= len(ascii_uppercase):
        raise ValueError("the letter selector supports up to 25 visible records")
    letters = {r.memory_id: letter for r, letter in zip(visible, ascii_uppercase)}
    if text_only:
        lines = ["Choose the notice that applies. Return its letter or Z if none applies.", POLICY,
                 "ID | posted | notice"]
        lines += [f"{letters[r.memory_id]} | {r.recorded_at} | {r.text}" for r in visible]
    else:
        lines = ["Choose the evidence that applies. Return its letter or Z if none applies.",
                 "ID | subject | relation | value | valid from | until (exclusive) | recorded | shift | replaces"]
        for r in visible:
            lines.append(" | ".join(map(str, (letters[r.memory_id], r.subject, r.relation, r.value,
                                              r.valid_from, r.valid_until or "-", r.recorded_at,
                                              r.condition or "-", letters.get(r.supersedes, "-")))))
    lines.append(query.text)
    return "\n".join(lines), {**{letter: key for key, letter in letters.items()}, ABSTAIN: None}


def training_pairs(episodes, probes="all"):
    """Training groups; the prompts of one group share a gradient step.

    "e2e4" keeps the first run's two pairs per episode: the as-known pair (E4) and the
    current/history half of the switching triplet (E2). "all" adds every other probe of the
    episode, so abstention and conditional exceptions are trained too. Valid-time pairs stay
    together, and the triplet's third query, which repeats its first, is left out.
    """
    if probes not in ("e2e4", "all"):
        raise ValueError(f"unknown probe set {probes}")
    pairs = []
    for ep in episodes:
        if ep.source not in ("timelinegen", "timelinegen-nl") or ep.split != "train":
            raise ValueError("paired SFT takes only a TimelineGen training split")
        groups = {}
        for i, p in enumerate(ep.probes):
            if p.bitemporal_pair is not None:
                groups.setdefault(("cutoff", p.bitemporal_pair), []).append(p)
            if p.switch_group is not None:
                groups.setdefault(("switch", p.switch_group), []).append(p)
            if probes == "all":
                if p.valid_time_pair is not None:
                    groups.setdefault(("valid", p.valid_time_pair), []).append(p)
                elif p.bitemporal_pair is None and p.switch_group is None:
                    groups[("single", i)] = [p]
        for (kind, _), members in groups.items():
            if kind == "switch":
                if len(members) != 3 or not members[1].reactivation:
                    raise ValueError("expected a current/history/current switching group")
                members = members[:2]
            if kind != "single" and len(members) != 2:
                raise ValueError("expected a complete pair")
            pair = []
            for p in members:
                prompt, choices = choice_prompt(ep.records, p.query, ep.source.endswith("-nl"))
                label = next(letter for letter, key in choices.items() if key == p.gold_id)
                pair.append((prompt, label))
            pairs.append(pair)
    if not pairs:
        raise ValueError("no paired training examples")
    return pairs


class LetterSelector:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = "left"
        self.tokens = {}
        self.input_tokens = 0
        self.text_only = False  # set for notice (-nl) data; see choice_prompt
        for letter in ascii_uppercase:
            ids = tokenizer.encode(letter, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"choice {letter} must encode to a single token")
            self.tokens[letter] = ids[0]
        if len(set(self.tokens.values())) != len(self.tokens):
            raise ValueError("choice letters must have distinct token IDs")

    def logits(self, prompts):
        rendered = [self.tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
            enable_thinking=False) for p in prompts]
        batch = self.tokenizer(rendered, add_special_tokens=False, padding=True,
                               return_tensors="pt").to(self.model.device)
        self.input_tokens = int(batch.attention_mask.sum().item())
        positions = (batch.attention_mask.cumsum(-1) - 1).clamp_min(0)
        return self.model(**batch, position_ids=positions,
                          use_cache=False, logits_to_keep=1).logits[:, -1].float()

    def choose_batch(self, items):
        """Score each public prompt against its own letter-to-record mapping."""
        import torch

        prompts, mappings = zip(*items, strict=True)
        with torch.inference_mode():
            logits = self.logits(prompts)
            predictions = []
            for row, choices in zip(logits, mappings, strict=True):
                letters = list(choices)
                best = row[[self.tokens[letter] for letter in letters]].argmax().item()
                predictions.append(choices[letters[best]])
        return predictions

    def select(self, records, query):
        return self.choose_batch([choice_prompt(records, query, self.text_only)])[0]


def fit_pairs(selector, pairs, args, run):
    import torch

    rng = Random(args.seed)
    optimizer = torch.optim.AdamW((p for p in selector.model.parameters() if p.requires_grad),
                                  lr=args.learning_rate)
    if run is not None:
        run.define_metric("train/*", step_metric="train/step")
    total = len(pairs) * args.epochs
    if args.max_steps is not None:
        total = min(total, args.max_steps)
    selector.model.train()
    step = seen = paired = 0
    with (args.output / "training.jsonl").open("w", encoding="utf-8") as history, \
            progress(total, "Paired SFT", "step") as bar:
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(pairs)
            for pair in pairs:
                prompts, labels = zip(*pair, strict=True)
                logits = selector.logits(prompts)
                targets = torch.tensor([selector.tokens[key] for key in labels], device=logits.device)
                loss = torch.nn.functional.cross_entropy(logits, targets)
                if not torch.isfinite(loss):
                    raise ValueError("non-finite paired SFT loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                step += 1
                seen += len(labels)
                paired += int(len(labels) == 2)
                values = {"step": step, "epoch": epoch, "loss": loss.item(), "groups_seen": step,
                          "pairs_seen": paired,
                          "examples_seen": seen, "learning_rate": args.learning_rate,
                          "prompt_tokens": selector.input_tokens, "target_tokens": len(labels)}
                history.write(json.dumps(values) + "\n")
                history.flush()
                advance(bar, loss=f"{values['loss']:.3f}")
                if run is not None:
                    run.log({f"train/{key}": value for key, value in values.items()})
                if step == total:
                    return


def run_experiment(args):
    import torch
    from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(args.seed)
    evaluation = list(read_episodes(args.data))
    if not evaluation or len({(ep.source, ep.split) for ep in evaluation}) != 1:
        raise ValueError("provide a single nonempty held-out evaluation split")
    # Any held-out split may be scored (TimelineGen dev/test, stress timelines, external probes).
    if evaluation[0].split == "train":
        raise ValueError("paired SFT evaluation expects a held-out split, not train")
    training = list(read_episodes(args.train)) if args.command == "train" else []
    validate_split(training + evaluation)
    pairs = training_pairs(training, args.train_probes) if args.command == "train" else []
    if args.eval_families is not None:
        family_ids = sorted({ep.family_id for ep in evaluation})
        if not 1 <= args.eval_families <= len(family_ids):
            raise ValueError(f"--eval-families must be in [1, {len(family_ids)}]")
        selected = set(Random(args.seed).sample(family_ids, args.eval_families))
        evaluation = [ep for ep in evaluation if ep.family_id in selected]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.startswith("cuda") and not torch.cuda.is_bf16_supported() else torch.bfloat16
    # Use the immutable public revision by default. A local directory supplies its own weights.
    adapter = getattr(args, "adapter", None)
    saved = PeftConfig.from_pretrained(adapter) if adapter is not None else None
    model_id = args.model or (saved.base_model_name_or_path if saved else MODEL)
    revision = args.revision or (saved.revision if saved else None) or (REVISION if model_id == MODEL else None)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(device=device, dtype=str(dtype), revision=revision, available_groups=len(pairs),
                  available_pairs=sum(len(group) == 2 for group in pairs),
                  available_examples=sum(len(group) for group in pairs),
                  train_episodes=len(training), eval_episodes=len(evaluation),
                  eval_family_ids=sorted({ep.family_id for ep in evaluation}), split=evaluation[0].split)
    config["model"] = model_id
    manifest = args.output / "config.json"
    if manifest.exists():
        raise FileExistsError(f"{manifest} exists. Choose a new --output for this run.")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype,
                                                 device_map={"": device})
    selector = LetterSelector(model, tokenizer)
    selector.text_only = evaluation[0].source.endswith("-nl")
    if any(ep.source.endswith("-nl") != selector.text_only for ep in training):
        raise ValueError("train and evaluate on the same input form (structured fields or notice text)")
    config["parameters"] = model.num_parameters()
    with manifest.open("x", encoding="utf-8") as out:
        out.write(json.dumps(config, indent=2) + "\n")
    with tracking(f"paired-sft-{args.command}-{evaluation[0].split}", args.output, config) as run:
        if args.command == "train":
            model.eval()
            evaluate_methods(evaluation, ["qwen_base"], {"qwen_base": selector}, args.output / "base", run,
                             default_log_interval=1)
            selector.model = get_peft_model(model, LoraConfig(
                r=args.rank, lora_alpha=2 * args.rank, target_modules=["q_proj", "v_proj"],
                lora_dropout=0., task_type="CAUSAL_LM", revision=revision))
            fit_pairs(selector, pairs, args, run)
            selector.model.save_pretrained(args.output / "adapter")
        elif adapter is not None:
            selector.model = PeftModel.from_pretrained(model, adapter)
        selector.model.eval()
        method = "paired_sft" if args.command == "train" or adapter is not None else "qwen_base"
        folder = "adapted" if method == "paired_sft" else "base"
        evaluate_methods(evaluation, [method], {method: selector}, args.output / folder, run, default_log_interval=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", help="base checkpoint (defaults to the saved adapter base or Qwen3-1.7B)")
    common.add_argument("--revision")
    common.add_argument("--data", type=Path, default=Path("data/processed/timelinegen/dev.jsonl"))
    common.add_argument("--output", type=Path, required=True)
    common.add_argument("--device")
    common.add_argument("--eval-families", type=int, help="score all worlds of this many seeded families")
    common.add_argument("--seed", type=int, default=911)
    fit = commands.add_parser("train", parents=[common])
    fit.add_argument("--train", type=Path, default=Path("data/processed/timelinegen/train.jsonl"))
    fit.add_argument("--train-probes", choices=["all", "e2e4"], default="all",
                     help="all probes of each training episode, or only the E2 and E4 pairs")
    fit.add_argument("--epochs", type=int, default=1)
    fit.add_argument("--max-steps", type=int)
    fit.add_argument("--learning-rate", type=float, default=2e-4)
    fit.add_argument("--rank", type=int, default=8)
    evaluate = commands.add_parser("evaluate", parents=[common])
    evaluate.add_argument("--adapter", type=Path, help="omit to measure the unadapted checkpoint")
    args = parser.parse_args()
    if args.eval_families is not None and args.eval_families < 1:
        parser.error("--eval-families must be positive")
    if args.command == "train" and (min(args.epochs, args.rank) < 1 or args.learning_rate <= 0 or
                                    (args.max_steps is not None and args.max_steps < 1)):
        parser.error("epochs, rank, learning-rate and max-steps must be positive")
    run_experiment(args)


if __name__ == "__main__":
    main()

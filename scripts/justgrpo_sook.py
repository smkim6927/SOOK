"""JustGRPO on SOOK-Real with one GPU and LoRA (docs/53; not reported by default).

  python scripts/justgrpo_sook.py --condition view --output experiments/runs/dllm-LLaDA-8B-Instruct/justgrpo-view-s777
  python scripts/justgrpo_sook.py --condition ans --pilot --output .../pilot-ans    # 2 steps: time and memory

Rollouts (left-to-right sampling), group advantages and the clipped per-token loss are JustGRPO's own functions
(grpo.py of the pinned commit, sook.lm.dllm.REPO); the loop follows its train.py on one process. What differs:
  - prompts and rewards are SOOK-Real's (sook.lm.dllm, data from `python -m sook.lm.dllm build`)
  - --loss-positions until-end (default) sums the per-token loss up to each completion's first end token instead of
    over every one of gen_length positions; the positions after it repeat the end token. The per-token weight is
    JustGRPO's (1 / gen_length / valid samples). `all` is JustGRPO's loss unchanged.
  - the defaults fit one A100 40GB in our budget: 8 generations per prompt (JustGRPO: 16), 4 prompts per step
    (64), 60 steps (LoRA: 200), gen_length 64 (256); LoRA rank, targets and learning rate are JustGRPO's.
Writes <output>/adapter (PEFT), config.json (decoding for sook.lm.evaluate: answer or view-rule), log.jsonl, done.
"""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from random import Random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from sook.lm import dllm  # noqa: E402

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]  # JustGRPO's train.py


@dataclass
class Config:
    condition: str = "view"
    output: str = ""
    data: str = str(ROOT / "data/processed/dllm-justgrpo")
    model: str = dllm.MODEL
    repo: str = str(dllm.REPO)
    seed: int = 777
    total_steps: int = 60
    grad_accum: int = 4
    generations: int = 8
    gen_length: int = 64
    lr: float = 5e-5
    lora_r: int = 128
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    max_grad_norm: float = 1.0
    loss_positions: str = "until-end"
    save_every: int = 20
    pilot: bool = False


def justgrpo(repo):
    """JustGRPO's grpo and utils.distributed modules (its folder first on the path, ours after)."""
    sys.path.insert(0, str(repo))
    import grpo
    import utils.distributed as dist
    return grpo, dist


def end_ids(tokenizer):
    ids = {tokenizer.eos_token_id}
    for t in ("<|eot_id|>", "<|endoftext|>"):
        i = tokenizer.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != getattr(tokenizer, "unk_token_id", None):
            ids.add(i)
    return {i for i in ids if i is not None}


def loss_until_end(model, inputs, valid_samples, accelerator, gen_length, ends, eps=0.2, gain=1.0, temperature=1.0,
                   mask_id=dllm.MASK_ID):
    """JustGRPO's logprob_loss over the positions up to and with each completion's first end token."""
    import torch
    import torch.nn.functional as F
    advantages, generated, prompt_len = inputs["advantages"], inputs["generated_ids"], inputs["prompt_len"]
    batch, device = advantages.shape[0], generated.device
    prompt, completion = generated[:, :prompt_len], generated[:, prompt_len:]
    is_end = torch.zeros_like(completion, dtype=torch.bool)
    for i in ends:
        is_end |= completion == i
    first = torch.where(is_end.any(1), is_end.float().argmax(1), torch.full((batch,), gen_length - 1, device=device))
    valid = accelerator.gather(valid_samples).float().mean().item()
    scale = gain / gen_length / (valid + 1e-5)
    for t in range(int(first.max().item()) + 1):
        keep = (first >= t).float()
        x = torch.cat([prompt, completion[:, :t],
                       torch.full((batch, gen_length - t), mask_id, device=device, dtype=generated.dtype)], dim=1)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
            logits = model(x).logits / temperature
        lp = F.log_softmax(logits[:, prompt_len + t, :].float(), dim=-1).gather(-1, completion[:, t:t + 1]).squeeze(-1)
        ratio = (lp - lp.detach()).exp()
        loss = -torch.min(ratio * advantages, ratio.clamp(1 - eps, 1 + eps) * advantages)
        accelerator.backward((loss * keep).mul(scale).sum())
    return int(first.max().item()) + 1


def load_rows(cfg):
    path = Path(cfg.data) / f"{cfg.condition}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run python -m sook.lm.dllm build")
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def batches(rows, seed):
    """One row at a time, in a fresh shuffled order each pass (JustGRPO: batch size 1 per device)."""
    rng, epoch = Random(f"justgrpo/{seed}"), 0
    while True:
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in order:
            yield {"problems": [rows[i]["prompt"]], "rows": [rows[i]]}
        epoch += 1


def reward_fn(batch, responses, num_generations, device):
    import torch
    row = batch["rows"][0]
    return torch.tensor([dllm.reward(row, r) for r in responses], device=device)


def load_model(cfg, device):
    import torch
    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(cfg.model, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model.eval().to(device)
    if hasattr(model, "model") and hasattr(model.model, "set_activation_checkpointing"):
        model.model.set_activation_checkpointing("whole_layer")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    tokenizer.pad_token_id = dllm.MASK_ID  # as JustGRPO
    return model, tokenizer


def train(cfg, model=None, tokenizer=None, device=None):
    """The loop; `model` and `tokenizer` are given by tests (a small model on the CPU)."""
    import torch
    grpo, dist = justgrpo(cfg.repo)
    out = Path(cfg.output)
    out.mkdir(parents=True, exist_ok=True)
    dist.init()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg.seed)
    if model is None:
        model, tokenizer = load_model(cfg, device)
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                             target_modules=[t for t in LORA_TARGETS if any(n.endswith(t) for n, _ in
                                                             model.named_modules())], task_type="CAUSAL_LM"))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, betas=(0.9, 0.999),
                                  eps=1e-8, weight_decay=0.0)
    accelerator = dist.get_accelerator()
    model, optimizer = accelerator.prepare(model, optimizer)
    rows, ends = load_rows(cfg), end_ids(tokenizer)
    feed = batches(rows, cfg.seed)
    steps = 2 if cfg.pilot else cfg.total_steps
    accum = 1 if cfg.pilot else cfg.grad_accum
    log = (out / "log.jsonl").open("a")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for step in range(steps):
        start = time.time()
        optimizer.zero_grad(set_to_none=True)
        seen, positions = [], []
        for _ in range(accum):
            batch = next(feed)
            model.eval()
            inputs = grpo.sample(model=model, batch=batch, tokenizer=tokenizer, device=device, reward_fn=reward_fn,
                                 num_generations=cfg.generations, steps=cfg.gen_length, gen_length=cfg.gen_length)
            inputs["advantages"] = grpo.compute_group_advantages(inputs["rewards"], cfg.generations)
            valid = (inputs["advantages"] != 0).sum()
            model.train()
            if cfg.loss_positions == "all":
                grpo.logprob_loss(model=model, inputs=inputs, valid_samples=valid, gain=1.0, accelerator=accelerator,
                                  gen_length=cfg.gen_length)
                positions.append(cfg.gen_length)
            else:
                positions.append(loss_until_end(model, inputs, valid, accelerator, cfg.gen_length, ends))
            seen.append((batch["rows"][0]["kind"], inputs["rewards"].float().mean().item(), int(valid)))
        for param in model.parameters():
            if param.grad is not None:
                torch.nan_to_num(param.grad, nan=0, posinf=0, neginf=0, out=param.grad)
        grad = accelerator.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        optimizer.step()
        times.append(time.time() - start)
        by = {k: [r for kind, r, _ in seen if kind == k] for k in ("answer", "scope")}
        entry = {"step": step + 1, "reward": sum(r for _, r, _ in seen) / len(seen), "seconds": round(times[-1], 1),
                 "grad_norm": float(grad), "valid": sum(v for *_, v in seen), "loss_positions": positions,
                 **{f"reward_{k}": sum(v) / len(v) for k, v in by.items() if v}}
        log.write(json.dumps(entry) + "\n")
        log.flush()
        print(json.dumps(entry), flush=True)
        if not cfg.pilot and ((step + 1) % cfg.save_every == 0 or step + 1 == steps):
            accelerator.unwrap_model(model).save_pretrained(out / "adapter", safe_serialization=True)
    infer = "view-rule" if cfg.condition == "view" else "answer"
    config = {"condition": f"justgrpo-{cfg.condition}", "model": cfg.model, "justgrpo": dllm.REPO_COMMIT, **asdict(cfg),
              "objective": {"infer": infer, "keep_cutoff": True}}
    if cfg.pilot:
        peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
        report = {"seconds_per_step_one_prompt": sum(times) / len(times), "peak_gib": peak,
                  "estimate_hours": sum(times) / len(times) * cfg.grad_accum * cfg.total_steps / 3600,
                  "for": {"total_steps": cfg.total_steps, "grad_accum": cfg.grad_accum, "generations": cfg.generations}}
        (out / "pilot.json").write_text(json.dumps(report, indent=1) + "\n")
        print("pilot:", json.dumps(report), flush=True)
        return report
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    (out / "done").write_text("")
    return config


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name, field in Config.__dataclass_fields__.items():
        flag = "--" + name.replace("_", "-")
        if field.type is bool or field.type == "bool":
            p.add_argument(flag, action="store_true")
        else:
            kind = {"int": int, "float": float}.get(field.type if isinstance(field.type, str) else field.type.__name__, str)
            p.add_argument(flag, type=kind, default=field.default, required=name == "output",
                           choices=("ans", "view") if name == "condition" else
                           ("until-end", "all") if name == "loss_positions" else None)
    cfg = Config(**vars(p.parse_args(argv)))
    return train(cfg)


if __name__ == "__main__":
    main()

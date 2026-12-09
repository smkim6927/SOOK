"""Train, calibrate and evaluate a CTD reasoner on SOOK-JTD.

  python -m sook.ctd.train --config CONFIG.json --output experiments/runs/ctd [--set key=value ...]
  python -m sook.ctd.train --smoke --output /tmp/ctd-smoke          # hash encoder, a few cases, CPU

Run folder: <output>/<run id>, run id = ctd-<track>-<representation>-<interaction>[tags]-s<seed>-<identity hash>.
The identity covers every config field (the encoder revision among them: pin it), the data release
(its manifest hash, or the hashes of the split files), the featurisation (data.FEATURES) and the
metric version, so a changed setting, data or featurisation never reuses another run's folder,
checkpoint or W&B run; `--print-run-id` prints the id without training (scripts use it instead of
globbing run folders). A checkpoint is resumed only with the same identity and the same resolved
encoder revision; a different repository commit is recorded and reported. It holds config.json,
provenance.json (repo commit, encoder and its revision, data manifest hash, scorer and metric
versions), checkpoints/last.pt and best.pt, calibration.pt, eval/<split>/{metrics.json,
predictions.jsonl} and summary.json. An existing last.pt of the same configuration is resumed:
model, optimiser, scheduler, stage, epoch, position in the epoch, best dev score, random states and
the frozen references of the preference objectives (the initial projection for TPOUR, the reasoner
as it was when the reasoning stage began for set preference), so a resumed run never rebuilds a
reference from weights that have already been trained. The end-of-epoch checkpoint is written after
that epoch's dev evaluation, so an interruption never skips one. An interrupted run ends with the
same weights as an uninterrupted one (tests/test_ctd_resume.py). Mixed precision is bf16 autocast
without a gradient scaler, so it has no state of its own. Progress bars show the time left; W&B
(opt-in, sook.tracking) gets losses, learning rate, gradient norm, GPU memory, step time, dev metrics
and the final metrics.

Stages:
  1. representation pretraining (pretrain_epochs > 0 and representation contrastive,
     contrastive_role or tpour): the semantic projection with InfoNCE, or TPOUR-style InfoNCE +
     preference against the frozen initial projection
  2. reasoning: joint cross entropy (or multi-positive) on the rules' candidate distributions, plus
     the decision head, the evidence head and optionally the SOOK set-level preference against the
     model as it was when this stage started; the best dev joint exact match is kept
  3. calibration on the calibration split with the reasoner frozen
  4. evaluation on dev, calibration and the test splits
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import torch

from evaluation.bench_qa import repo_commit
from sook.ctd import losses
from sook.ctd.config import Config
from sook.ctd.data import D1_LABELS, FEATURES, ROLES, load_examples, read_transcriptions
from sook.ctd.encoder import EmbeddingCache, build_encoder
from sook.ctd.evaluate import evaluate, fit_calibrators, write
from sook.ctd.model import CTDModel, collate
from sook.tracking import progress, tracking

METRICS = "jtd-joint-v1"


def seed_all(seed, deterministic=True):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available():  # the math attention kernel; flash and memory-efficient ones are not deterministic
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)


def data_fingerprint(config):
    """SHA-256 of the data release: its manifest (which lists every file's hash), or, without one,
    the hashes of the split files this configuration reads."""
    folder = Path(config.data)
    manifest = folder / "manifest.json"
    if manifest.exists():
        return hashlib.sha256(manifest.read_bytes()).hexdigest()
    files = dict.fromkeys([config.train_split, config.dev_split, config.calibration_split, *config.test_splits])
    parts = {s: hashlib.sha256((folder / f"{s}.jsonl").read_bytes()).hexdigest() if (folder / f"{s}.jsonl").exists()
             else None for s in files}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def identity(config):
    """What a run's results depend on besides the code: every config field, the data release, the
    featurisation and the metric version."""
    return {"config": config.digest(), "data": data_fingerprint(config), "features": FEATURES, "metrics": METRICS}


def identity_digest(config):
    return hashlib.sha256(json.dumps(identity(config), sort_keys=True).encode()).hexdigest()[:12]


def run_id(config):
    """ctd-<track>-<representation>-<interaction>[-b<budget>][-sp][-pre<n>][-mp]-s<seed>-<identity hash>:
    readable and unique (the hash covers every config field, the data release, the features and the metrics)."""
    tags = "".join(t for t, on in ((f"-b{config.interaction_budget}", config.interaction_budget > 0),
                                   ("-sp", config.set_preference > 0), (f"-pre{config.pretrain_epochs}",
                                   config.pretrain_epochs > 0), ("-mp", config.loss == "multi_positive")) if on)
    return f"ctd-{config.track}-{config.representation}-{config.interaction}{tags}-s{config.seed}-{identity_digest(config)}"


def read_split(config, split):
    path = Path(config.data) / f"{split}.jsonl"
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return cases[:config.limit] if config.limit else cases


def examples_for(config, split, cases):
    transcriptions = read_transcriptions(config.transcriptions, split) if config.track == "nl_extracted" else None
    return load_examples(cases, visibility=config.visibility, lang=config.lang, transcriptions=transcriptions), transcriptions


def schedule(optimizer, total, warmup):
    """Linear warm-up over `warmup` of the steps, then linear decay to zero."""
    warm = max(1, int(total * warmup))

    def factor(step):
        if step < warm:
            return (step + 1) / warm
        return max(0.0, (total - step) / max(1, total - warm))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def frozen_copy(module):
    """A frozen reference: a copy that is never trained."""
    copy_ = copy.deepcopy(module).eval()
    for p in copy_.parameters():
        p.requires_grad_(False)
    return copy_


def state(model, optimizer, sched, epoch, batch, step, best, config, stage, references, provenance):
    return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": sched.state_dict(),
            "epoch": epoch, "batch": batch, "step": step, "best": best, "identity": identity_digest(config),
            "encoder_revision": provenance["encoder_revision"], "repo_commit": provenance["repo_commit"], "stage": stage,
            "references": {k: m.state_dict() for k, m in references.items() if m is not None},
            "rng": {"python": random.getstate(), "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}


def restore(path, model, optimizer, sched, config, references, provenance):
    """Load last.pt into the model, optimiser and scheduler, its frozen references into `references`
    (a reference that the checkpoint holds is rebuilt from it, never from the current weights) and
    restore the random states. Refuses a checkpoint of another identity (configuration, data release,
    features, metrics) or made with another encoder revision."""
    saved = torch.load(path, weights_only=False)
    if saved.get("identity") != identity_digest(config):
        raise RuntimeError(f"{path} belongs to another configuration, data release or featurisation")
    if saved.get("encoder_revision") != provenance["encoder_revision"]:
        raise RuntimeError(f"{path} was made with encoder revision {saved.get('encoder_revision')}, not "
                           f"{provenance['encoder_revision']}: pin `encoder_revision` or start a new run")
    if saved.get("repo_commit") != provenance["repo_commit"]:
        print(f"note: resuming a checkpoint of commit {saved.get('repo_commit')} with {provenance['repo_commit']}",
              flush=True)
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    sched.load_state_dict(saved["scheduler"])
    for name, weights in saved.get("references", {}).items():
        if references.get(name) is None:
            references[name] = frozen_copy(model if name == "reasoner" else model.encoder.semantic)
        references[name].load_state_dict(weights)
    random.setstate(saved["rng"]["python"])
    torch.set_rng_state(saved["rng"]["torch"])
    if saved["rng"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
    return saved


def save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def pretrain_batch(model, examples, cache, config, reference):
    """Representation loss for a batch: rule context query vs its versions' lines."""
    queries, docs, owner, pos, accepted = [], [], [], [], []
    for ex in examples:
        for rid in ex.observed.rules:
            group = ex.observed.groups[rid]
            versions = [c for c in group if c.version != "insufficient"]
            positives = [c.version for c, y in zip(group, ex.target["positives"][rid]) if y > 0]
            if not versions or not any(c.version in positives for c in versions):
                continue
            anchor = next(it.key for it in group[-1].items if it.role == ROLES.index("anchor"))
            queries.append(ex.observed.texts.get(rid, rid) + "\n" + ex.observed.texts.get(anchor, anchor))
            start = len(docs)
            docs += [ex.observed.texts.get(c.version, c.version) for c in versions]
            owner.append((start, len(docs)))
            pos.append(start + [c.version for c in versions].index(next(v for v in positives if v in
                                                                         [c.version for c in versions])))
            accepted.append({start + k for k, c in enumerate(versions) if c.version in positives})
    if not queries:
        return None
    device = next(model.parameters()).device
    qv, dv = cache.encode(queries).to(device), cache.encode(docs).to(device)
    q, d = model.encoder.project(qv), model.encoder.project(dv)
    if model.encoder.use_role:
        q = q + model.encoder.role.weight[ROLES.index("anchor")]
        d = d + model.encoder.role.weight[ROLES.index("candidate")]
    allowed = torch.ones(len(queries), len(docs), dtype=torch.bool, device=device)
    hard = torch.zeros_like(allowed)
    for i, ((a, b), p, acc) in enumerate(zip(owner, pos, accepted)):
        for j in acc - {p}:
            allowed[i, j] = False                    # another acceptable version is never a negative
        for j in range(a, b):
            hard[i, j] = j not in acc
    positive = torch.tensor(pos, device=device)
    if config.representation == "tpour":
        with torch.no_grad():
            ref = torch.nn.functional.normalize(reference(qv), dim=-1) @ torch.nn.functional.normalize(reference(dv), dim=-1).T
        return losses.tpour(q, d, positive, allowed, hard, ref / config.temperature, lam=config.tpour_lambda,
                            beta=config.beta, temperature=config.temperature)
    return losses.info_nce(q, d, positive, allowed, config.temperature)[0]


def reasoning_loss(model, batch, config, reference=None):
    out = model(batch)
    logits = out["logits"]
    parts = {}
    if config.loss == "multi_positive":
        parts["versions"] = losses.multi_positive(logits, batch.positives)
    else:
        parts["versions"] = losses.joint_ce(logits, batch.positives, batch.group_case)
    parts["decision"] = config.decision_weight * losses.decision_loss(out["decision"], batch.d1, batch.d2, len(D1_LABELS))
    parts["evidence"] = config.evidence_weight * losses.evidence_loss(out["evidence"], batch.evidence, batch.mask,
                                                                       batch.positives, batch.group_cands)
    if config.set_preference > 0 and reference is not None:
        with torch.no_grad():
            ref_logits = reference(batch)["logits"]
        parts["set_preference"] = config.set_preference * losses.set_preference(logits, batch.positives, ref_logits,
                                                                               config.beta)
    total = sum(parts.values())
    values = {k: float(v.detach()) for k, v in parts.items()}
    if not torch.isfinite(total):
        raise FloatingPointError(f"non-finite loss: {values}")
    return total, values


def batches(n, size, seed, epoch):
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 1000 + epoch)).tolist()
    return [order[i:i + size] for i in range(0, n, size)]


def train(config, output, *, max_steps=None):
    """Run the stages; returns the run folder. `max_steps` stops early (tests of resuming)."""
    if config.num_threads:
        torch.set_num_threads(config.num_threads)
    seed_all(config.seed, config.deterministic)
    folder = Path(output) / run_id(config)
    folder.mkdir(parents=True, exist_ok=True)
    config.save(folder / "config.json")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = build_encoder(config)
    cache = EmbeddingCache(encoder, config.cache)
    manifest = Path(config.data) / "manifest.json"
    files = json.loads(manifest.read_text(encoding="utf-8")).get("files") if manifest.exists() else None
    provenance = {"repo_commit": repo_commit(), "run_id": run_id(config), "identity": identity(config),
                  "encoder": encoder.name, "encoder_revision": encoder.revision,
                  "tokenizer": getattr(encoder, "tokenizer", None), "pooling": getattr(encoder, "pooling", None),
                  "max_length": getattr(encoder, "max_length", None), "encoder_setting": cache.setting,
                  "data": config.data, "data_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()
                  if manifest.exists() else None, "data_files": files, "features": FEATURES, "metrics": METRICS,
                  "track": config.track, "seed": config.seed, "torch": torch.__version__, "device": device}
    (folder / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    if config.calibration_split in (config.train_split, config.dev_split):
        raise ValueError("the calibration split must not be the training or model-selection split")
    splits = {s: read_split(config, s) for s in
              dict.fromkeys([config.train_split, config.dev_split, config.calibration_split, *config.test_splits])}
    seen = {c["family_id"] for s in (config.train_split, config.dev_split) for c in splits[s]}
    if seen & {c["family_id"] for c in splits[config.calibration_split]}:
        raise ValueError("calibration families also occur in the training or dev split")
    data = {s: examples_for(config, s, cases) for s, cases in splits.items()}
    texts = sorted({t for ex_list, _ in data.values() for ex in ex_list for t in ex.observed.texts.values()} | {"insufficient"})
    with progress(len(texts), "embed record texts", "text") as bar:
        cache.encode(texts, bar=bar)
    cache.save()
    train_ex = data[config.train_split][0]
    model = CTDModel(encoder.dim, config).to(device)
    provenance["parameters"] = {"total": sum(p.numel() for p in model.parameters()),
                                "interaction": sum(p.numel() for p in model.interaction.parameters())}
    (folder / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    per_epoch = (len(train_ex) + config.batch_size - 1) // config.batch_size
    pre = config.pretrain_epochs if config.representation in ("contrastive", "contrastive_role", "tpour") else 0
    total = max(1, per_epoch * (config.epochs + pre))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    sched = schedule(optimizer, total, config.warmup)
    epoch, start_batch, step, best = 0, 0, 0, -1.0
    # frozen references of the preference objectives, made from the initial weights (TPOUR) or when the
    # reasoning stage begins (set preference), kept in every checkpoint and restored from it
    references = {"projection": frozen_copy(model.encoder.semantic) if pre and config.representation == "tpour"
                  else None, "reasoner": None}
    last = folder / "checkpoints" / "last.pt"
    if last.exists():
        saved = restore(last, model, optimizer, sched, config, references, provenance)
        epoch, start_batch, step, best = saved["epoch"], saved["batch"], saved["step"], saved["best"]
        print(f"resumed {last} at epoch {epoch}, batch {start_batch}, step {step}", flush=True)
    use_amp = config.amp and device == "cuda"
    rid = run_id(config)
    stopped = False
    with tracking(rid, folder, config.to_dict(), group="ctd", job_type="train", id=rid, resume="allow") as wb:
        for ep in range(epoch, pre + config.epochs):
            stage = "pretrain" if ep < pre else "reason"
            if stage == "reason" and config.set_preference > 0 and references["reasoner"] is None:
                references["reasoner"] = frozen_copy(model)   # the model as the reasoning stage begins
            model.train()
            plan = batches(len(train_ex), config.batch_size, config.seed, ep)
            with progress(len(plan), f"{stage} epoch {ep + 1}/{pre + config.epochs}", "batch") as bar:
                if bar is not None and start_batch:
                    bar.update(start_batch)
                for b_i in range(start_batch, len(plan)):
                    began = time.time()
                    chunk = [train_ex[i] for i in plan[b_i]]
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        if stage == "pretrain":
                            loss = pretrain_batch(model, chunk, cache, config, references["projection"])
                            parts = {"pretrain": float(loss.detach())} if loss is not None else {}
                        else:
                            loss, parts = reasoning_loss(model, collate(chunk, cache).to(device), config,
                                                         references["reasoner"])
                    if loss is not None:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                        optimizer.step()
                    sched.step()
                    step += 1
                    if wb is not None and loss is not None:
                        wb.log({**{f"train/{k}": v for k, v in parts.items()}, "train/loss": float(loss.detach()),
                                "train/lr": sched.get_last_lr()[0], "train/grad_norm": float(norm),
                                "train/step_seconds": time.time() - began, "train/epoch": ep,
                                **({"gpu/max_memory_gb": torch.cuda.max_memory_allocated() / 2**30}
                                   if device == "cuda" else {})}, step=step)
                    if bar is not None:
                        bar.update(1)
                        bar.set_postfix(loss=f"{float(loss.detach()):.3f}" if loss is not None else "-")
                    if step % config.checkpoint_every == 0 or (max_steps and step >= max_steps):
                        save(state(model, optimizer, sched, ep, b_i + 1, step, best, config, stage, references,
                                   provenance), last)
                    if max_steps and step >= max_steps:
                        stopped = True
                        break
            if stopped:
                break
            start_batch = 0
            if stage == "reason" and (ep + 1 - pre) % config.eval_every == 0:
                dev_cases = splits[config.dev_split]
                _, dev, _ = evaluate(model, dev_cases, data[config.dev_split][0], cache, batch_size=config.batch_size,
                                     device=device, bins=config.calibration_bins,
                                     sources=data[config.dev_split][1])
                score = dev["hybrid"]["joint"]["rate"] or 0.0
                print(f"epoch {ep + 1}: dev joint {score:.3f}, JVA {dev['neural']['jva']:.3f}", flush=True)
                if wb is not None:
                    wb.log({"dev/joint": score, "dev/jva": dev["neural"]["jva"],
                            "dev/version_accuracy": dev["neural"]["version_accuracy"]}, step=step)
                if score > best:
                    best = score
                    save({"model": model.state_dict(), "epoch": ep + 1, "dev_joint": score,
                          "identity": identity_digest(config)}, folder / "checkpoints" / "best.pt")
            # after the dev evaluation: a run interrupted during it redoes the epoch's end, never skips it
            save(state(model, optimizer, sched, ep + 1, 0, step, best, config, stage, references, provenance), last)
        if stopped:
            return folder
        finish(config, folder, model, cache, splits, data, device, wb)
    return folder


def finish(config, folder, model, cache, splits, data, device, wb):
    """Calibrate with the reasoner frozen, then evaluate every split."""
    best = folder / "checkpoints" / "best.pt"
    if best.exists():
        model.load_state_dict(torch.load(best, weights_only=False)["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cal_split = config.calibration_split
    rows, _, preds = evaluate(model, splits[cal_split], data[cal_split][0], cache, batch_size=config.batch_size,
                              device=device, bins=config.calibration_bins, sources=data[cal_split][1])
    calibrators = fit_calibrators(preds, splits[cal_split])
    save(calibrators, folder / "calibration.pt")
    summary = {"run_id": run_id(config), "calibrators": sorted(calibrators)}
    for split in dict.fromkeys([config.dev_split, cal_split, *config.test_splits]):
        rows, metrics, preds = evaluate(model, splits[split], data[split][0], cache, calibrators,
                                        batch_size=config.batch_size, device=device, bins=config.calibration_bins,
                                        sources=data[split][1])
        metrics.update(split=split, run_id=run_id(config), track=config.track, calibration_fitted_on=cal_split)
        write(folder / "eval" / split, rows, metrics, preds)
        summary[split] = {"joint_hybrid": metrics["hybrid"]["joint"]["rate"], "jva_neural": metrics["neural"]["jva"],
                          "version_accuracy": metrics["neural"]["version_accuracy"],
                          "candidate_recall": metrics["candidates"]["recall"],
                          "ece_temperature": metrics["calibration"].get("temperature", {}).get("ece")}
        if wb is not None:
            wb.summary.update({f"{split}/{k}": v for k, v in summary[split].items() if v is not None})
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def smoke_config(**overrides):
    """A download-free configuration for CPU smoke runs (hash encoder, few cases, few epochs)."""
    values = dict(encoder="hash", encoder_dim=128, latent=64, rank=8, max_order=3, epochs=2, batch_size=8, limit=48,
                  checkpoint_every=10, amp=False, num_threads=2, cache="/tmp/ctd-cache")
    values.update(overrides)
    return Config(**values)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("experiments/runs/ctd"))
    parser.add_argument("--set", nargs="*", default=[], help="key=value overrides (JSON values)")
    parser.add_argument("--smoke", action="store_true", help="hash encoder, 48 cases per split, 2 epochs")
    parser.add_argument("--print-run-id", action="store_true", help="print the run id of this configuration and stop")
    args = parser.parse_args(argv)
    overrides = {}
    for item in args.set:
        k, v = item.split("=", 1)
        try:
            overrides[k] = json.loads(v)
        except json.JSONDecodeError:
            overrides[k] = v
    config = smoke_config(**overrides) if args.smoke else Config.load(args.config, **overrides)
    if args.print_run_id:
        print(run_id(config))
        return
    print(f"run {run_id(config)} -> {args.output}", flush=True)
    train(config, args.output)


if __name__ == "__main__":
    main()

"""Latent representation analysis of a trained CTD reasoner (descriptive; no claim of reasoning).

  python -m sook.ctd.probe RUN_FOLDER --split test_iid [--limit 300] [--out RUN_FOLDER/probe/<split>]

Saves, for reproducibility, the item latents of every rule's predicted candidate set
(latents.npy), the frozen text embeddings (semantic.npy), the numeric features (numeric.npy),
item metadata (items.jsonl), PCA coordinates (pca.json; UMAP too when `umap` is installed), and
report.json with:

probes (logistic regression; families split 70/30, so no family is in both halves):
  role        the item's temporal role, from the latent
  order       for two dated records of one set: is the first earlier, from [z_i, z_j, z_i - z_j]
  dependency  is the record gold evidence for the case (part of the derivation)
controls for each probe:
  capacity    a linear probe and a one-hidden-layer probe; a control task with labels permuted within
              each role (selectivity = accuracy - control accuracy, Hewitt & Liang 2019)
  lexical     the same probe on the frozen text embedding alone (what words already give)
  metadata    the same probe on the explicit numeric features alone (what the inputs already state)
interventions (on the model's version predictions, flip rate of the chosen candidate):
  role swap   clause-event items get the anchor role / random items get a random role (control)
  time flip   a clause event's position relative to its clause's version start is flipped (sign of
              the difference) / a random numeric column is perturbed by the same amount (control)
  ablation    the subspace spanned by the role probe's top directions is projected out of every item
              latent / a random subspace of the same rank (control); joint version accuracy drop

Visualisation and probe accuracy describe what is linearly decodable; they do not by themselves
show that the model reasons logically.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from sook.ctd.config import Config
from sook.ctd.data import COL, ROLES, load_examples
from sook.ctd.encoder import EmbeddingCache, build_encoder
from sook.ctd.evaluate import check_run
from sook.ctd.model import CTDModel, collate


def family_half(family):
    return int(hashlib.sha256(family.encode()).hexdigest(), 16) % 10 < 7


def fit_probe(x, y, train, hidden=0, epochs=300, seed=911):
    """Accuracy on the held-out half of a softmax probe (linear, or one hidden layer)."""
    torch.manual_seed(seed)
    classes = int(y.max()) + 1
    x = (x - x[train].mean(0)) / x[train].std(0).clamp_min(1e-6)
    net = (torch.nn.Linear(x.shape[1], classes) if not hidden else
           torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.GELU(), torch.nn.Linear(hidden, classes)))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(epochs):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(x[train]), y[train]).backward()
        opt.step()
    with torch.no_grad():
        acc = float((net(x[~train]).argmax(-1) == y[~train]).float().mean()) if (~train).any() else float("nan")
        majority = float((y[~train] == torch.mode(y[train]).values).float().mean()) if (~train).any() else float("nan")
    return acc, majority, net


def control_labels(y, groups, seed=911):
    """Labels permuted within each group (control task)."""
    g = torch.Generator().manual_seed(seed)
    out = y.clone()
    for value in groups.unique():
        idx = (groups == value).nonzero().squeeze(-1)
        out[idx] = y[idx[torch.randperm(len(idx), generator=g)]]
    return out


def probe_all(name, inputs, y, train, groups):
    result = {}
    for source, x in inputs.items():
        lin, majority, _ = fit_probe(x, y, train)
        mlp, _, _ = fit_probe(x, y, train, hidden=64)
        ctl, _, _ = fit_probe(x, control_labels(y, groups), train)
        result[source] = {"linear": lin, "mlp": mlp, "control_task": ctl, "selectivity": lin - ctl, "majority": majority}
    return {name: result}


@torch.no_grad()
def collect(model, examples, cache, device):
    """Items of each rule's predicted candidate: latents, semantic, numeric, metadata."""
    model.eval()
    lat, sem, num, meta = [], [], [], []
    for start in range(0, len(examples), 16):
        chunk = examples[start:start + 16]
        batch = collate(chunk, cache).to(device)
        out = model(batch)
        cands = batch.group_cands.cpu()
        for g_i, (e_i, rid) in enumerate(batch.groups):
            valid = cands[g_i][cands[g_i] >= 0]
            row = int(valid[int(out["logits"][g_i][: len(valid)].argmax())])
            n = int(batch.mask[row].sum())
            lat.append(out["latent"][row, :n].float().cpu())
            sem.append(batch.semantic[batch.sem_index[row, :n]].cpu())
            num.append(batch.numeric[row, :n].cpu())
            ex = chunk[e_i]
            for j, key in enumerate(batch.keys[row][:n]):
                meta.append({"case_id": ex.case_id, "family_id": ex.family_id, "rule": rid, "candidate": batch.versions[row],
                             "key": key, "role": ROLES[int(batch.role[row, j])], "role_id": int(batch.role[row, j]),
                             "evidence": key in ex.target["evidence"],
                             "before_candidate_start": float(batch.numeric[row, j, COL["candidate_start_sign"]]) < 0,
                             "date_missing": bool(batch.numeric[row, j, COL["date_missing"]] > 0),
                             "years": float(batch.numeric[row, j, COL["abs_years"]])})
    return torch.cat(lat), torch.cat(sem), torch.cat(num), meta


@torch.no_grad()
def flip_rate(model, examples, cache, device, edit):
    """Share of rules whose chosen candidate changes when `edit(batch)` modifies the batch in place."""
    model.eval()
    changed = total = 0
    for start in range(0, len(examples), 16):
        batch = collate(examples[start:start + 16], cache).to(device)
        before = model(batch)["logits"].argmax(-1)
        if not edit(batch):
            continue
        after = model(batch)["logits"].argmax(-1)
        changed += int((before != after).sum())
        total += before.numel()
    return changed / total if total else None


@torch.no_grad()
def version_accuracy(model, examples, cache, device):
    model.eval()
    hits = total = 0
    for start in range(0, len(examples), 16):
        batch = collate(examples[start:start + 16], cache).to(device)
        logits = model(batch)["logits"]
        pick = logits.argmax(-1)
        hits += int(batch.positives.gather(1, pick.unsqueeze(-1)).squeeze(-1).gt(0).sum())
        total += pick.numel()
    return hits / total if total else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", default="test_iid")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--rank", type=int, default=4, help="subspace rank for the ablation")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    config = Config.load(args.run / "config.json")
    out = args.out or args.run / "probe" / args.split
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = build_encoder(config)
    check_run(args.run, encoder)
    cache = EmbeddingCache(encoder, config.cache)
    lines = (Path(config.data) / f"{args.split}.jsonl").read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines[: args.limit]]
    examples = load_examples(cases, visibility=config.visibility, lang=config.lang)
    model = CTDModel(encoder.dim, config).to(device)
    best = args.run / "checkpoints" / "best.pt"
    model.load_state_dict(torch.load(best if best.exists() else args.run / "checkpoints" / "last.pt",
                                     weights_only=False)["model"])
    lat, sem, num, meta = collect(model, examples, cache, device)
    np.save(out / "latents.npy", lat.numpy())
    np.save(out / "semantic.npy", sem.numpy())
    np.save(out / "numeric.npy", num.numpy())
    (out / "items.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta), encoding="utf-8")
    train = torch.tensor([family_half(m["family_id"]) for m in meta])
    roles = torch.tensor([m["role_id"] for m in meta])
    report = {"split": args.split, "items": len(meta), "run": str(args.run)}
    inputs = {"latent": lat, "lexical_semantic_only": sem, "metadata_numeric_only": num}
    report["probes"] = probe_all("role", inputs, roles, train, torch.zeros_like(roles))
    evidence = torch.tensor([int(m["evidence"]) for m in meta])
    report["probes"].update(probe_all("dependency", inputs, evidence, train, roles))
    # order: pairs of dated items inside a set (consecutive items, both dated)
    pairs, labels, owners = [], [], []
    for i in range(len(meta) - 1):
        a, b = meta[i], meta[i + 1]
        if (a["case_id"], a["rule"]) == (b["case_id"], b["rule"]) and not a["date_missing"] and not b["date_missing"] \
                and a["years"] != b["years"]:
            pairs.append((i, i + 1))
            labels.append(int(a["years"] < b["years"]))
            owners.append(train[i])
    if pairs:
        i, j = torch.tensor([p[0] for p in pairs]), torch.tensor([p[1] for p in pairs])
        pair_inputs = {k: torch.cat([v[i], v[j], v[i] - v[j]], -1) for k, v in inputs.items()}
        report["probes"].update(probe_all("order", pair_inputs, torch.tensor(labels), torch.stack(owners),
                                          roles[i]))
    # interventions
    anchor, event = ROLES.index("anchor"), ROLES.index("clause_event")
    g = torch.Generator().manual_seed(911)

    def role_swap(batch):
        hit = batch.role == event
        batch.role[hit] = anchor
        return bool(hit.any())

    def role_random(batch):
        real = batch.mask & (batch.role != event)
        pick = real & (torch.rand(real.shape, generator=g) < 0.2).to(real.device)
        batch.role[pick] = torch.randint(1, len(ROLES), (int(pick.sum()),), generator=g).to(batch.role.device)
        return bool(pick.any())

    def time_flip(batch):
        hit = (batch.role == event) & (batch.numeric[..., COL["owner_start_missing"]] == 0)
        batch.numeric[..., COL["owner_start_sign"]][hit] *= -1
        batch.numeric[..., COL["owner_start_scaled"]][hit] *= -1
        return bool(hit.any())

    def time_random(batch):
        hit = (batch.role == event) & (batch.numeric[..., COL["owner_start_missing"]] == 0)
        column = int(torch.randint(0, len(COL), (1,), generator=g))
        batch.numeric[..., column][hit] *= -1
        return bool(hit.any())

    report["interventions"] = {
        "role_swap_clause_event_to_anchor": flip_rate(model, examples, cache, device, role_swap),
        "role_swap_random_control": flip_rate(model, examples, cache, device, role_random),
        "time_flip_clause_event_vs_owner_start": flip_rate(model, examples, cache, device, time_flip),
        "time_random_column_control": flip_rate(model, examples, cache, device, time_random)}
    base = version_accuracy(model, examples, cache, device)
    _, _, probe = fit_probe(lat, roles, train)
    weight = probe.weight.detach()
    top = torch.linalg.svd(weight, full_matrices=False).Vh[: args.rank].T          # [d, rank]
    rand = torch.linalg.qr(torch.randn(lat.shape[1], args.rank, generator=g)).Q
    ablation = {"version_accuracy": base}
    for name, basis in (("role_subspace", top), ("random_subspace", rand)):
        proj = (basis @ basis.T).to(device)
        hook = model.encoder.register_forward_hook(lambda m, i, o, proj=proj: o - o @ proj)
        ablation[name] = version_accuracy(model, examples, cache, device)
        hook.remove()
    report["interventions"]["ablation"] = ablation
    centered = lat - lat.mean(0)
    _, _, v = torch.pca_lowrank(centered, q=min(10, lat.shape[1]))
    coords = (centered @ v[:, :2]).tolist()
    (out / "pca.json").write_text(json.dumps([{"x": x, "y": y, **{k: m[k] for k in ("role", "evidence", "case_id")}}
                                              for (x, y), m in zip(coords, meta)]) + "\n", encoding="utf-8")
    try:
        import umap  # optional
        emb = umap.UMAP(random_state=911).fit_transform(lat.numpy())
        (out / "umap.json").write_text(json.dumps(emb.tolist()) + "\n", encoding="utf-8")
        report["umap"] = True
    except ImportError:
        report["umap"] = "not installed (pip install umap-learn)"
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

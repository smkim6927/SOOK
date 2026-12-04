"""Learn the selection rule from raw dates and links instead of resolver-computed features.

The starter gate receives `withdrawn` and `newer_effective_count`, which already apply the
resolver's revocation and effective-date rules. This selector only sees, for a candidate a,
its own key/scope/validity facts and, for every other visible record b, raw comparisons:
which effective day and which recording day is later, whether either `supersedes` the other,
whether their conditions match, and b's own key/scope/validity facts. A shared pair encoder
is pooled by sum and max over b; a learned null score competes for abstention. Training uses
only the TimelineGen train split, like the starter gate.

PYTHONPATH=src:. python experiments/audit/relational_gate.py [--seeds 5]
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from benchmarks.schema import read_episodes
from benchmarks.timelinegen.generator import generate
from evaluation.metrics import summarize
from evaluation.runner import run_episode
from sook.retrieval import in_scope, matches, relevance

OOD = Path("experiments/runs/audit/ood")
SCENARIOS = ("jitter", "chain", "postpone", "unlinked", "distractors")


def unary(r, q, revoked, with_revoked_flag):
    values = [float(matches(r, q)), float(in_scope(r, q)),
              float(r.condition is not None and r.condition == q.condition),
              float(r.valid_from > q.valid_at),
              float(r.valid_until is not None and r.valid_until <= q.valid_at),
              relevance(r, q)]
    if with_revoked_flag:
        values.append(float(r.memory_id in revoked))
    return values


def encode(records, query, with_revoked_flag):
    """Unary rows [n, u] and pair rows [n, n, u + u + 9]; the diagonal is masked out."""
    revoked = {r.supersedes for r in records if r.supersedes is not None}
    u = torch.tensor([unary(r, query, revoked, with_revoked_flag) for r in records])
    rows = []
    for a in records:
        row = []
        for b in records:
            row.append([
                b.valid_from > a.valid_from, b.valid_from == a.valid_from, b.valid_from < a.valid_from,
                b.recorded_at > a.recorded_at, b.recorded_at == a.recorded_at, b.recorded_at < a.recorded_at,
                b.supersedes == a.memory_id, a.supersedes == b.memory_id, b.condition == a.condition])
        rows.append(row)
    rel = torch.tensor(rows, dtype=torch.float32)
    n = len(records)
    pair = torch.cat([u[:, None, :].expand(n, n, -1), u[None, :, :].expand(n, n, -1), rel], -1)
    mask = ~torch.eye(n, dtype=torch.bool)
    return u, pair, mask


class RelationalGate(nn.Module):
    def __init__(self, unary_dim, hidden=32):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(2 * unary_dim + 9, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.out = nn.Sequential(nn.Linear(unary_dim + 2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.null = nn.Parameter(torch.zeros(1))
        self.unary_dim = unary_dim

    def scores(self, u, pair, mask):
        h = self.pair(pair) * mask[..., None]
        pooled_max = h.masked_fill(~mask[..., None], 0.).max(1).values if mask.any() else h.sum(1)
        s = self.out(torch.cat([u, h.sum(1), pooled_max], -1)).squeeze(-1)
        return torch.cat([s, self.null])

    @torch.no_grad()
    def select(self, records, query):
        records = list(records)
        if not records:
            return None
        s = self.scores(*encode(records, query, self.unary_dim == 7))
        best = s.max()
        if s[-1] == best:
            return None
        tied = [r for r, v in zip(records, s[:-1]) if v == best]
        latest = max(r.recorded_at for r in tied)
        tied = [r for r in tied if r.recorded_at == latest]
        return None if len({r.value for r in tied}) > 1 else min(r.memory_id for r in tied)


def examples(episodes, with_revoked_flag):
    out = []
    for ep in episodes:
        for p in ep.probes:
            visible = [r for r in ep.records if r.recorded_at <= p.query.known_at]
            target = next((i for i, r in enumerate(visible) if r.memory_id == p.gold_id), len(visible))
            out.append((*encode(visible, p.query, with_revoked_flag), target))
    return out


def fit(train, seed, with_revoked_flag, epochs=150):
    torch.manual_seed(seed)
    data = examples(train, with_revoked_flag)
    model = RelationalGate(7 if with_revoked_flag else 6)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    order = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for i in torch.randperm(len(data), generator=order).tolist():
            u, pair, mask, target = data[i]
            loss = nn.functional.cross_entropy(model.scores(u, pair, mask)[None], torch.tensor([target]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def evidence(model, episodes):
    s = summarize([row for ep in episodes for row in run_episode(ep, "sook_gate", model)])
    return {k: s[k] for k in ("evidence_accuracy", "suppression_leakage", "reactivation_accuracy",
                              "bitemporal_paired_accuracy")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("experiments/runs/audit/relational_gate.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    episodes = list(generate(30, 911))
    train = [e for e in episodes if e.split == "train"]
    sets = {"timelinegen test": [e for e in episodes if e.split == "test"]}
    for name in SCENARIOS:
        path = OOD / f"{name}.jsonl"
        if not path.exists():
            raise SystemExit(f"{path} is missing. Run experiments/audit/ood_stress.py first.")
        sets[name] = list(read_episodes(path))
    report = {}
    for flag in (False, True):
        variant = "raw links + revoked flag" if flag else "raw links only"
        report[variant] = {}
        for seed in range(args.seeds):
            model = fit(train, 911 + seed, flag)
            result = {name: evidence(model, eps) for name, eps in sets.items()}
            report[variant][seed] = result
            print(f"{variant:26} seed {seed}: " + "  ".join(
                f"{name.split()[0]} {r['evidence_accuracy']['hits']}/{r['evidence_accuracy']['n']}"
                for name, r in result.items()), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

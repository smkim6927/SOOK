"""The CTD reasoner: candidate-version scoring over evidence sets, in rule-dependency order.

For every rule the question asks about, each candidate (a visible version or "insufficient") is
scored by an interaction module over its evidence set (data.py); a softmax over the rule's
candidates gives the rule's version distribution. Rules are scored level by level: an exemption
clause item carries the referenced rule's predicted probability of passing its threshold
(sum over that rule's candidates of p(candidate) x "the fact passes this version's threshold",
an observable comparison) and of being insufficient, from the model's own lower-level
predictions. Gold never enters this path.

Heads: version logits per rule; a neural-only decision head (D1 / D2 labels from the rules'
probability-weighted set summaries; reported separately from the hybrid decisions that
symbolic execution of the predicted versions gives, see evaluate.py); an evidence head (which
records of the chosen candidate's set are evidence); a latent confidence head (fitted only on the
calibration split after the reasoner is frozen, see calibration.py).
"""
from dataclasses import dataclass

import torch
from torch import nn

from sook.ctd.data import COL, D1_LABELS, D2_LABELS, INSUFFICIENT, NUMERIC
from sook.ctd.interactions import build_interaction, masked_mean
from sook.ctd.temporal import TemporalEncoder

NEG = -1e9  # a finite stand-in for -inf where a softmax or cross entropy must stay finite


@dataclass
class Batch:
    semantic: torch.Tensor      # [U, S] unique record-text vectors
    sem_index: torch.Tensor     # [M, N] -> semantic rows
    role: torch.Tensor          # [M, N]
    op: torch.Tensor            # [M, N]
    numeric: torch.Tensor       # [M, N, F]
    mask: torch.Tensor          # [M, N]
    ref_group: torch.Tensor     # [M, N] group whose pass probability an exemption item reads (-1: none)
    passes: torch.Tensor        # [M] observable: does the fact pass this candidate's threshold (gate rules)
    insufficient: torch.Tensor  # [M] is the "insufficient" candidate
    group_cands: torch.Tensor   # [G, C] candidate rows (-1: padding)
    group_level: torch.Tensor   # [G]
    group_case: torch.Tensor    # [G]
    positives: torch.Tensor     # [G, C] targets (training and evaluation only)
    evidence: torch.Tensor      # [M, N] targets: the record is gold evidence
    d1: torch.Tensor            # [E] targets (-1: none)
    d2: torch.Tensor            # [E]
    keys: list                  # [M][N] record ids (python)
    versions: list              # [M] candidate version ids
    groups: list                # [G] (case index, rule id)
    cases: list                 # [E] case ids

    def to(self, device):
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                setattr(self, name, value.to(device))
        return self


def collate(examples, cache):
    """A Batch from Examples; `cache` maps record texts to frozen vectors (encoder.EmbeddingCache)."""
    rows, groups, texts, text_row = [], [], [], {}
    group_index = {}
    for e_i, ex in enumerate(examples):
        for rid in ex.observed.rules:
            group_index[e_i, rid] = len(groups)
            groups.append((e_i, rid))
    width = max([len(c.items) for ex in examples for g in ex.observed.groups.values() for c in g] + [1])
    group_cands = []
    for g_i, (e_i, rid) in enumerate(groups):
        ex = examples[e_i]
        mine = []
        for cand in ex.observed.groups[rid]:
            mine.append(len(rows))
            rows.append((e_i, g_i, cand))
        group_cands.append(mine)
    m, f = len(rows), len(NUMERIC)
    sem_index = torch.zeros(m, width, dtype=torch.long)
    role = torch.zeros(m, width, dtype=torch.long)
    op = torch.zeros(m, width, dtype=torch.long)
    numeric = torch.zeros(m, width, f)
    mask = torch.zeros(m, width, dtype=torch.bool)
    ref_group = torch.full((m, width), -1, dtype=torch.long)
    evidence = torch.zeros(m, width)
    passes, insufficient, keys, versions = torch.zeros(m), torch.zeros(m, dtype=torch.bool), [], []
    for r_i, (e_i, g_i, cand) in enumerate(rows):
        ex = examples[e_i]
        keys.append([it.key for it in cand.items])
        versions.append(cand.version)
        passes[r_i], insufficient[r_i] = cand.passes, cand.version == INSUFFICIENT
        for j, it in enumerate(cand.items):
            text = ex.observed.texts.get(it.key, it.key)
            if text not in text_row:
                text_row[text] = len(texts)
                texts.append(text)
            sem_index[r_i, j], role[r_i, j], op[r_i, j] = text_row[text], it.role, it.op
            numeric[r_i, j] = torch.tensor(it.numeric)
            mask[r_i, j] = True
            if it.ref_rule:
                ref_group[r_i, j] = group_index.get((e_i, it.ref_rule), -1)
            evidence[r_i, j] = float(it.key in ex.target["evidence"])
    c = max([len(x) for x in group_cands] + [1])
    gc = torch.full((len(groups), c), -1, dtype=torch.long)
    pos = torch.zeros(len(groups), c)
    for g_i, mine in enumerate(group_cands):
        gc[g_i, :len(mine)] = torch.tensor(mine, dtype=torch.long)
        e_i, rid = groups[g_i]
        pos[g_i, :len(mine)] = torch.tensor(examples[e_i].target["positives"][rid])
    level = torch.tensor([examples[e].observed.level[r] for e, r in groups], dtype=torch.long)
    return Batch(semantic=cache.encode(texts), sem_index=sem_index, role=role, op=op, numeric=numeric, mask=mask,
                 ref_group=ref_group, passes=passes, insufficient=insufficient, group_cands=gc, group_level=level,
                 group_case=torch.tensor([e for e, _ in groups], dtype=torch.long), positives=pos, evidence=evidence,
                 d1=torch.tensor([ex.target["d1"] for ex in examples], dtype=torch.long),
                 d2=torch.tensor([ex.target["d2"] for ex in examples], dtype=torch.long),
                 keys=keys, versions=versions, groups=groups, cases=[ex.case_id for ex in examples])


class CTDModel(nn.Module):
    def __init__(self, sem_dim, config):
        super().__init__()
        d = config.latent
        self.config = config
        self.encoder = TemporalEncoder(sem_dim, d, config.representation, config.dropout)
        self.interaction = build_interaction(config.interaction, d, rank=config.rank, max_order=config.max_order,
                                             heads=config.heads, layers=config.attention_layers,
                                             dropout=config.dropout, match=config.match_parameters,
                                             budget=config.interaction_budget)
        self.decision = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, len(D1_LABELS) + len(D2_LABELS)))
        self.evidence = nn.Linear(2 * d, 1)

    def items(self, batch, rows, numeric):
        return self.encoder(batch.semantic[batch.sem_index[rows]], batch.role[rows], batch.op[rows], numeric)

    def forward(self, batch, detach_dependencies=False):
        """{"logits": [G, C] (-inf padding), "latent": [M, N, d], "summary": [M, d], "decision": [E, 8],
        "evidence": [M, N]}."""
        m, width = batch.mask.shape
        g = batch.group_cands.shape[0]
        scores = torch.full((m,), float("-inf"), device=batch.mask.device)
        latent = None
        pass_prob = torch.zeros(g, device=batch.mask.device)
        unknown_prob = torch.zeros(g, device=batch.mask.device)
        cand_group = torch.full((m,), -1, dtype=torch.long, device=batch.mask.device)
        for gi in range(g):
            valid = batch.group_cands[gi][batch.group_cands[gi] >= 0]
            cand_group[valid] = gi
        for level in sorted(set(batch.group_level.tolist())):
            groups = (batch.group_level == level).nonzero().squeeze(-1)
            rows = torch.isin(cand_group, groups).nonzero().squeeze(-1)
            if rows.numel() == 0:
                continue
            numeric = batch.numeric[rows].clone()
            refs = batch.ref_group[rows]
            has = refs >= 0
            if has.any():
                src = refs.clamp_min(0)
                p_pass, p_unknown = pass_prob[src], unknown_prob[src]
                if detach_dependencies:
                    p_pass, p_unknown = p_pass.detach(), p_unknown.detach()
                numeric[..., COL["exempt_pass"]] = torch.where(has, p_pass, numeric[..., COL["exempt_pass"]])
                numeric[..., COL["exempt_unknown"]] = torch.where(has, p_unknown, numeric[..., COL["exempt_unknown"]])
            z = self.items(batch, rows, numeric)
            if latent is None:
                latent = torch.zeros(m, width, z.shape[-1], device=z.device, dtype=z.dtype)
            latent = latent.index_copy(0, rows, z)
            scores = scores.index_copy(0, rows, self.interaction(z, batch.mask[rows]).to(scores.dtype))
            for gi in groups.tolist():
                cands = batch.group_cands[gi][batch.group_cands[gi] >= 0]
                p = torch.softmax(scores[cands], 0)
                pass_prob = pass_prob.index_put((torch.tensor([gi], device=p.device),), (p * batch.passes[cands]).sum().reshape(1))
                unknown_prob = unknown_prob.index_put((torch.tensor([gi], device=p.device),),
                                                      (p * batch.insufficient[cands].to(p.dtype)).sum().reshape(1))
        safe = batch.group_cands.clamp_min(0)
        logits = torch.where(batch.group_cands >= 0, scores[safe], torch.full_like(scores[safe], float("-inf")))
        if latent is None:
            latent = torch.zeros(m, width, self.config.latent, device=batch.mask.device)
        summary = masked_mean(latent, batch.mask)                                   # [M, d]
        valid = batch.group_cands >= 0
        # masked softmax: padding gets probability 0 and a row without candidates gives 0, never NaN
        # (softmax over -inf, then nan_to_num, has a NaN gradient)
        probs = torch.softmax(logits.masked_fill(~valid, NEG), -1) * valid                # [G, C]
        rule_summary = (probs.unsqueeze(-1) * summary[safe] * valid.unsqueeze(-1)).sum(1)
        e = len(batch.cases)
        pooled = torch.zeros(e, rule_summary.shape[-1], device=rule_summary.device).index_add(0, batch.group_case, rule_summary)
        count = torch.zeros(e, device=rule_summary.device).index_add(0, batch.group_case, torch.ones(g, device=rule_summary.device))
        top = torch.full((e, rule_summary.shape[-1]), -1e4, device=rule_summary.device, dtype=rule_summary.dtype).scatter_reduce(
            0, batch.group_case.unsqueeze(-1).expand_as(rule_summary), rule_summary, "amax", include_self=True)
        top = torch.where(count.unsqueeze(-1) > 0, top, torch.zeros_like(top))
        case_vec = torch.cat([pooled / count.clamp_min(1).unsqueeze(-1), top], -1)
        context = summary.unsqueeze(1).expand(-1, width, -1)
        return {"logits": logits, "latent": latent, "summary": summary, "case": case_vec,
                "decision": self.decision(case_vec), "evidence": self.evidence(torch.cat([latent, context], -1)).squeeze(-1)}

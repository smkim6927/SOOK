"""Training objectives on sequence log-probabilities (pure torch; no model, testable on CPU).

Notation for a pair of worlds x, x' with gold answers y, y': u1 = beta * [(log pi(y|x) - log ref(y|x))
- (log pi(y'|x) - log ref(y'|x))] is world x's DPO margin for y over y'; u2 the same for world x' with
the roles swapped.

  per_world_dpo   softplus(-u1) + softplus(-u2): one Bradley-Terry preference per world (the exact
                  likelihood of two independent labels; SymMPO's pair loss)
  twinpo          softplus(-(u1 + u2)): one preference between the two matchings of answers to worlds
                  (C2-DPO's L_c). Never larger than per_world_dpo, so one world can compensate the other
  twinipo         ((u1 + u2) / beta - 1 / (2 tau))^2: the IPO form for deterministic preferences
  weighted_nll    NLL with per-token weights (CFR repair: confident errors weigh 1 + gamma)
  impact_bce      the impact head: per output, [changed by a correction, changed by the cutoff]
  grpo            group-normalised advantages times the token-mean log-probability of each sample
"""
import torch
import torch.nn.functional as F


def token_logps(logits, labels):
    """Per-token log-probabilities of `labels` (shifted inside) and the mask of scored tokens.

    logits [B, T, V] for inputs [B, T]; labels [B, T] with -100 where not scored (prompt, padding)."""
    logits, labels = logits[:, :-1].float(), labels[:, 1:]
    mask = labels != -100
    safe = labels.masked_fill(~mask, 0)
    logps = torch.gather(F.log_softmax(logits, dim=-1), 2, safe.unsqueeze(-1)).squeeze(-1)
    return logps * mask, mask


def seq_logp(logits, labels):
    """Summed log-probability of each sequence's scored tokens: [B]."""
    logps, _ = token_logps(logits, labels)
    return logps.sum(-1)


def nll(logits, labels):
    """Mean negative log-likelihood over scored tokens."""
    logps, mask = token_logps(logits, labels)
    return -logps.sum() / mask.sum().clamp(min=1)


def weighted_nll(logits, labels, weights):
    """Token-weighted NLL: sum(w * -log p) over scored tokens / their number. `weights` [B, T] is aligned
    with `labels` (1 for ordinary tokens), so a weight above 1 adds loss without changing the scale."""
    logps, mask = token_logps(logits, labels)
    return -(logps * weights[:, 1:].to(logps.dtype)).sum() / mask.sum().clamp(min=1)


def dpo(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta):
    """Standard DPO loss per item: softplus(-beta * ((pc - rc) - (pr - rr)))."""
    return F.softplus(-beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)))


def twin_margins(policy, ref, beta):
    """(u1, u2) from log-probabilities keyed ("x","y"), ("x","y'"), ("x'","y'"), ("x'","y")."""
    r = lambda w, a: policy[w, a] - ref[w, a]  # noqa: E731
    return beta * (r("x", "y") - r("x", "y'")), beta * (r("x'", "y'") - r("x'", "y"))


def per_world_dpo(u1, u2):
    return F.softplus(-u1) + F.softplus(-u2)


def twinpo(u1, u2):
    return F.softplus(-(u1 + u2))


def twinipo(u1, u2, beta, tau):
    return ((u1 + u2) / beta - 1 / (2 * tau)) ** 2


def impact_bce(logits, targets):
    """Binary cross-entropy of the impact head: logits and targets [N, 2]."""
    return F.binary_cross_entropy_with_logits(logits.float(), targets.float())


def group_advantages(rewards, eps=1e-4):
    """Rewards [G] of one prompt's samples -> (r - mean) / (std + eps); zeros when all are equal."""
    std = rewards.std(unbiased=False)
    return (rewards - rewards.mean()) / (std + eps) if std > 0 else torch.zeros_like(rewards)


def grpo(logits, labels, advantages):
    """-mean over samples of advantage x token-mean log-probability (no KL term, no clipping: one
    gradient step per batch of samples, so the ratio to the sampling policy is 1)."""
    logps, mask = token_logps(logits, labels)
    per_seq = logps.sum(-1) / mask.sum(-1).clamp(min=1)
    return -(advantages * per_seq).mean()

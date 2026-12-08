"""Training objectives.

Reasoning (on the candidate distributions of every rule):
  joint_ce        sum over a case's rules of -log p(gold version): the cross entropy of the joint
                  version vector under the model's factorisation (mean over cases)
  multi_positive  -log (sum over acceptable candidates of softmax(logits / tau)): every acceptable
                  version is a positive, so another valid answer is never pushed down as a negative
  set_preference  SOOK set-level preference: the gold candidate's evidence set over the highest-scoring
                  wrong one, relative to a frozen reference model's scores:
                  -log sigmoid(beta * [(s+ - s-) - (s_ref+ - s_ref-)])

Representation pretraining (document level, as in TPOUR; implemented independently of its code):
  info_nce        query = a rule's context (its line and its anchor event's line), positive = the
                  governing version's line, negatives = the other visible versions of the same rule
                  (semantically relevant, temporally misaligned: hard negatives) and the batch's other
                  versions; acceptable alternatives are masked out, never used as negatives
  preference      -log sigmoid(beta * [(s(q, d+) - s(q, d-)) - (s_ref(q, d+) - s_ref(q, d-))]) for the
                  aligned d+ against each misaligned d-; reference = the frozen initial projection
                  (reference=None drops the correction)
  tpour           lambda * info_nce + (1 - lambda) * preference
"""
import torch
import torch.nn.functional as F


def group_mask(logits):
    return torch.isfinite(logits)


def joint_ce(logits, positives, group_case):
    """Mean over cases of the summed per-rule cross entropy (the first acceptable candidate is the target)."""
    valid = positives.sum(-1) > 0
    if not valid.any():
        return logits.sum() * 0.0
    target = positives.argmax(-1)
    loss = F.cross_entropy(logits[valid], target[valid], reduction="none")
    cases = group_case[valid]
    per_case = torch.zeros(int(group_case.max()) + 1, device=logits.device).index_add(0, cases, loss)
    return per_case[torch.unique(cases)].mean()


def multi_positive(logits, positives, tau=1.0):
    valid = positives.sum(-1) > 0
    if not valid.any():
        return logits.sum() * 0.0
    scaled = logits[valid] / tau
    pos = scaled.masked_fill(positives[valid] <= 0, float("-inf"))
    return (torch.logsumexp(scaled, -1) - torch.logsumexp(pos, -1)).mean()


def preference(pos, neg, ref_pos=None, ref_neg=None, beta=0.3):
    margin = pos - neg
    if ref_pos is not None:
        margin = margin - (ref_pos - ref_neg)
    return -F.logsigmoid(beta * margin).mean()


def set_preference(logits, positives, ref_logits=None, beta=0.3):
    """Gold candidate set over the hardest wrong candidate set, per rule."""
    valid = (positives.sum(-1) > 0) & ((group_mask(logits) & (positives <= 0)).any(-1))
    if not valid.any():
        return logits.sum() * 0.0
    lg, ps = logits[valid], positives[valid]
    pos_idx = ps.argmax(-1)
    neg_scores = lg.masked_fill((ps > 0) | ~group_mask(lg), float("-inf"))
    neg_idx = neg_scores.argmax(-1)
    rows = torch.arange(lg.shape[0], device=lg.device)
    ref = None if ref_logits is None else ref_logits[valid]
    return preference(lg[rows, pos_idx], lg[rows, neg_idx],
                      None if ref is None else ref[rows, pos_idx], None if ref is None else ref[rows, neg_idx], beta)


def decision_loss(decision_logits, d1, d2, n1):
    loss = decision_logits.sum() * 0.0
    if (d1 >= 0).any():
        loss = loss + F.cross_entropy(decision_logits[d1 >= 0, :n1], d1[d1 >= 0])
    if (d2 >= 0).any():
        loss = loss + F.cross_entropy(decision_logits[d2 >= 0, n1:], d2[d2 >= 0])
    return loss


def evidence_loss(evidence_logits, targets, mask, positives, group_cands):
    """BCE on the records of each rule's gold candidate set (the set the answer rests on)."""
    rows = group_cands[(positives > 0) & (group_cands >= 0)]
    if rows.numel() == 0:
        return evidence_logits.sum() * 0.0
    m = mask[rows]
    return F.binary_cross_entropy_with_logits(evidence_logits[rows][m], targets[rows][m])


def info_nce(query, docs, positive, allowed, temperature=0.05):
    """query [Q, d], docs [D, d] (normalised inside), positive [Q] doc index, allowed [Q, D] (False:
    excluded, e.g. another acceptable version). Cross entropy over the allowed documents."""
    q, d = F.normalize(query, dim=-1), F.normalize(docs, dim=-1)
    scores = (q @ d.T / temperature).masked_fill(~allowed, float("-inf"))
    return F.cross_entropy(scores, positive), scores


def tpour(query, docs, positive, allowed, hard, ref_scores=None, *, lam=0.5, beta=0.3, temperature=0.05):
    """lambda * InfoNCE + (1 - lambda) * preference of the aligned document over each hard negative.
    hard: [Q, D] True for the misaligned versions of the query's own rule. ref_scores: [Q, D]
    similarities / temperature from the frozen reference projection (or None)."""
    ce, scores = info_nce(query, docs, positive, allowed, temperature)
    qi, di = hard.nonzero(as_tuple=True)
    if qi.numel() == 0 or lam >= 1:
        return ce
    pos, neg = scores[qi, positive[qi]], scores[qi, di]  # similarities / temperature, as in TPOUR's logits
    ref_pos = ref_neg = None
    if ref_scores is not None:
        ref_pos, ref_neg = ref_scores[qi, positive[qi]], ref_scores[qi, di]
    return lam * ce + (1 - lam) * preference(pos, neg, ref_pos, ref_neg, beta)

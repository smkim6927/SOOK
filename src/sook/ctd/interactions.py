"""Scoring an evidence set: one shared interface, five ways of combining the items.

Every module maps item latents x [B, N, d] with a mask [B, N] (True = real item) to a score [B].
Padding never changes a score (masked positions are excluded or neutral) and every module is
permutation invariant (no positional information). Sizes are handled by means rather than sums,
so a set does not score higher merely for having more items.

  unary         independent item scores, averaged
  bilinear      unary + the mean over item pairs of x_i^T W x_j (W low rank: d x r x d)
  mlp           DeepSets: rho([mean_i phi(x_i), max_i phi(x_i)]); with parameter matching its width is
                chosen so its parameter count equals the higher-order module's
  attention     transformer encoder layers over the items (no positions) + masked mean + linear; not
                parameter matched (one attention layer alone is larger than the higher-order module)
  higher_order  unary + low-rank multiplicative interactions of every order k <= K: for each of R
                rank components a_ir = tanh(u_r . x_i + b_r), the elementary symmetric polynomial
                e_k(a_1r, ..., a_nr) divided by C(n, k) (the mean of all k-wise products over the
                set), mixed by a linear layer. This is the standard CP / symmetric-polynomial
                factorisation of a multilinear set function; it is not claimed as a new architecture.

With a parameter budget (`budget` > 0) every kind is sized to about that many parameters, so a
comparison across kinds is not a comparison of sizes: unary becomes an independent per-item MLP
(hidden width), bilinear and higher_order grow their rank, mlp its width, and attention runs at a
projected width (a multiple of the heads) with feed-forward 2x that width.
"""
import math

import torch
from torch import nn


def masked_mean(x, mask):
    w = mask.unsqueeze(-1).to(x.dtype)
    return (x * w).sum(1) / w.sum(1).clamp_min(1.0)


class Unary(nn.Module):
    def __init__(self, d, **_):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, x, mask):
        return masked_mean(self.score(x), mask).squeeze(-1)


class ItemMLP(nn.Module):
    """Independent item scores from a one-hidden-layer MLP, averaged: no interaction between items."""
    def __init__(self, d, hidden=256, **_):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, x, mask):
        return masked_mean(self.score(x), mask).squeeze(-1)


class Bilinear(nn.Module):
    def __init__(self, d, rank=32, **_):
        super().__init__()
        self.unary = nn.Linear(d, 1)
        self.left, self.right = nn.Linear(d, rank, bias=False), nn.Linear(d, rank, bias=False)

    def forward(self, x, mask):
        m = mask.to(x.dtype)
        u = (self.unary(x).squeeze(-1) * m).sum(1)
        a, b = self.left(x) * m.unsqueeze(-1), self.right(x) * m.unsqueeze(-1)
        all_pairs = (a.sum(1) * b.sum(1)).sum(-1) - (a * b).sum((1, 2))  # sum over ordered pairs i != j
        n = m.sum(1)
        return u / n.clamp_min(1) + all_pairs / (n * (n - 1)).clamp_min(1)


class DeepSets(nn.Module):
    def __init__(self, d, hidden=256, **_):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.rho = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, x, mask):
        h = self.phi(x)
        top = h.masked_fill(~mask.unsqueeze(-1), torch.finfo(h.dtype).min).amax(1)
        top = torch.where(mask.any(1, keepdim=True), top, torch.zeros_like(top))
        return self.rho(torch.cat([masked_mean(h, mask), top], -1)).squeeze(-1)


class SetAttention(nn.Module):
    def __init__(self, d, heads=4, layers=2, hidden=None, dropout=0.1, width=None, **_):
        super().__init__()
        width = width or d
        self.project = nn.Linear(d, width) if width != d else nn.Identity()
        layer = nn.TransformerEncoderLayer(width, heads, hidden or 2 * width, dropout, batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(width, 1)

    def forward(self, x, mask):
        empty = ~mask.any(1)
        safe = mask | empty.unsqueeze(1)  # an all-padding row attends to itself rather than to nothing
        h = self.encoder(self.project(x), src_key_padding_mask=~safe)
        return self.out(masked_mean(h, mask)).squeeze(-1)


class HigherOrder(nn.Module):
    def __init__(self, d, rank=32, max_order=4, **_):
        super().__init__()
        self.max_order = max_order
        self.unary = nn.Linear(d, 1)
        self.factor = nn.Linear(d, rank)
        self.mix = nn.Linear(rank * max_order, 1)

    def forward(self, x, mask):
        n = mask.float().sum(1)
        a = torch.tanh(self.factor(x)).float() * mask.float().unsqueeze(-1)  # [B, N, R] in fp32; padding gives 0
        # e_k by the recurrence e_k <- e_k + a_i * e_{k-1} over items (exact, stable for |a| <= 1)
        e = [torch.ones_like(a[:, 0])] + [torch.zeros_like(a[:, 0]) for _ in range(self.max_order)]
        for i in range(a.shape[1]):
            ai = a[:, i]
            for k in range(self.max_order, 0, -1):
                e[k] = e[k] + ai * e[k - 1]
        feats = []
        for k in range(1, self.max_order + 1):
            count = torch.exp(torch.lgamma(n + 1) - torch.lgamma(torch.tensor(k + 1.0, device=x.device))
                              - torch.lgamma((n - k + 1).clamp_min(1)))  # C(n, k); 0 terms when n < k
            feats.append(torch.where((n >= k).unsqueeze(-1), e[k] / count.clamp_min(1).unsqueeze(-1),
                                     torch.zeros_like(e[k])))
        u = masked_mean(self.unary(x), mask).squeeze(-1).float()
        return u + self.mix(torch.cat(feats, -1).to(self.mix.weight.dtype)).squeeze(-1).float()


def parameters(module):
    return sum(p.numel() for p in module.parameters())


def fit(make, budget):
    """make(size) for the size >= 1 whose parameter count is nearest `budget` (counts grow with size;
    sizes are tried on the meta device, so no memory is spent on the large ones)."""
    def count(size):
        with torch.device("meta"):
            return parameters(make(size))
    hi = 1
    while count(hi) < budget:
        hi *= 2
    lo = hi // 2 + 1 if hi > 1 else 1
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (mid + 1, hi) if count(mid) < budget else (lo, mid)
    best = min((s for s in (lo - 1, lo) if s >= 1), key=lambda s: abs(count(s) - budget))
    return make(best)


def build_interaction(kind, d, *, rank=32, max_order=4, heads=4, layers=2, dropout=0.1, match=True, budget=0):
    """The interaction module. With `budget` > 0 every kind is sized to about `budget` parameters
    (see the module docstring). Otherwise, with `match`, the mlp's width h solves
    3h^2 + (d + 4)h + 1 = the higher-order module's parameter count (rounded to the nearest width)."""
    if budget > 0:
        make = {"unary": lambda s: ItemMLP(d, hidden=s), "bilinear": lambda s: Bilinear(d, rank=s),
                "mlp": lambda s: DeepSets(d, hidden=s), "higher_order": lambda s: HigherOrder(d, rank=s, max_order=max_order),
                "attention": lambda s: SetAttention(d, heads=heads, layers=layers, dropout=dropout, width=s * heads)}
        if kind not in make:
            raise ValueError(kind)
        return fit(make[kind], budget)
    if kind == "unary":
        return Unary(d)
    if kind == "bilinear":
        return Bilinear(d, rank=rank)
    if kind == "higher_order":
        return HigherOrder(d, rank=rank, max_order=max_order)
    if kind == "mlp":
        if not match:
            return DeepSets(d)
        budget = parameters(HigherOrder(d, rank=rank, max_order=max_order))
        width = (-(d + 4) + math.sqrt((d + 4) ** 2 + 12 * (budget - 1))) / 6
        return DeepSets(d, hidden=max(1, round(width)))
    if kind == "attention":
        return SetAttention(d, heads=heads, layers=layers, dropout=dropout)
    raise ValueError(kind)

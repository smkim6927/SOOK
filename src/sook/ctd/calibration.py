"""Confidence that a case is jointly correct (every selected version and every final decision).

Calibrators are fitted on the calibration split's predictions of a frozen reasoner and applied
unchanged to the test splits; the calibration split is never used for training or model choice.

  raw          the reasoner's joint probability: product over rules of p(chosen candidate)
  temperature  one temperature T for all rule logits (fitted by NLL of the gold candidates on the
               calibration split), then the same product
  logistic     logistic regression of joint correctness on [log raw, smallest margin, total entropy]
  latent       a small network on the case's latent summary plus the same three features, trained
               with binary cross entropy on calibration-split joint correctness

Cosine similarities are never read as probabilities. A logically insufficient answer (a predicted
"insufficient" version) is an answer like any other and is scored as such; selective abstention
(declining to answer below a confidence threshold) is reported separately as risk-coverage.

Metrics: Brier, ECE with an explicit bin count, NLL, AURC, the risk-coverage curve, and calibration
coverage (the largest share of cases that can be answered with risk at most a target, by
confidence threshold).
"""
import math

import torch
from torch import nn

from evaluation import calibration_metrics as cal


def features(logits):
    """Per-case quantities from per-rule logits grouped by case: list of [G_i, C] tensors -> [E, 3]
    (log joint probability, smallest top-1 minus top-2 margin, summed entropy)."""
    rows = []
    for lg in logits:
        if lg.numel() == 0:
            rows.append([math.log(1e-6), 0.0, 0.0])
            continue
        p = torch.softmax(lg, -1).nan_to_num(0.0)
        top = p.topk(min(2, p.shape[-1]), -1).values
        margin = (top[:, 0] - (top[:, 1] if top.shape[-1] > 1 else 0)).min()
        entropy = -(p * p.clamp_min(1e-12).log()).sum()
        rows.append([float(top[:, 0].clamp_min(1e-6).log().sum()), float(margin), float(entropy)])
    return torch.tensor(rows)


def fit_temperature(logits, targets, steps=200):
    """One temperature over all rules (LBFGS on log T); logits [G, C] (-inf padding), targets [G]."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=steps)
    finite = torch.isfinite(logits)
    safe = torch.where(finite, logits, torch.full_like(logits, -1e4))

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(safe / log_t.exp(), targets)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.detach().exp())


class Logistic(nn.Module):
    def __init__(self, n=3):
        super().__init__()
        self.linear = nn.Linear(n, 1)
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("scale", torch.ones(n))

    def forward(self, x):
        return self.linear((x - self.mean) / self.scale).squeeze(-1)

    def fit(self, x, y, steps=300, l2=1e-3):
        self.mean, self.scale = x.mean(0), x.std(0).clamp_min(1e-6)
        opt = torch.optim.LBFGS(self.parameters(), lr=0.5, max_iter=steps)

        def closure():
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(self(x), y) + l2 * self.linear.weight.pow(2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        return self


class LatentHead(nn.Module):
    """Confidence from the case's latent summary, margins and entropy (fitted after the reasoner is frozen)."""
    def __init__(self, d, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 3, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, latent, feats):
        return self.net(torch.cat([latent, feats], -1)).squeeze(-1)

    def fit(self, latent, feats, y, epochs=200, lr=1e-2, weight_decay=1e-3, seed=911):
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        for _ in range(epochs):
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(self(latent, feats), y).backward()
            opt.step()
        return self


def nll(confidence, correct):
    eps = 1e-6
    return -sum(math.log(c + eps) if y else math.log(1 - c + eps) for c, y in zip(confidence, correct)) / len(correct)


def coverage_at(confidence, correct, risk):
    """Largest share of cases answerable (most confident first, ties together) with error rate <= risk."""
    points, _ = cal.risk_coverage(confidence, correct)
    return max([cov for cov, r in points if r <= risk] + [0.0])


def report(confidence, correct, bins=10):
    """Calibration and selective-prediction metrics of one confidence method."""
    confidence = [min(1.0, max(0.0, float(c))) for c in confidence]
    correct = [bool(y) for y in correct]
    if not confidence:
        return {"n": 0}
    points, _ = cal.risk_coverage(confidence, correct)
    return {"n": len(confidence), "accuracy": sum(correct) / len(correct), "brier": cal.brier(confidence, correct),
            "ece": cal.ece(confidence, correct, bins), "ece_bins": bins, "nll": nll(confidence, correct),
            "aurc": cal.aurc(confidence, correct), "coverage_at_risk_0.05": coverage_at(confidence, correct, 0.05),
            "coverage_at_risk_0.10": coverage_at(confidence, correct, 0.10),
            "risk_coverage": [[round(c, 4), round(r, 4)] for c, r in points[:: max(1, len(points) // 50)]]}

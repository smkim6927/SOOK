"""Temporal role-conditioned item representation.

An item (one record in one candidate's evidence set, see data.py) becomes a latent vector from
three parts, fused by a small network:

  semantic   a trainable projection of the frozen text embedding of the record's line
  role       learned embeddings of the item's temporal role (anchor, candidate, version above /
             below the candidate, clause, clause event, lenity event, correction, ...) and of the
             clause operator it belongs to (all / any / at least / none / exemption / lenity)
  time       relative time (signed, scaled day differences to the candidate's start and end - its
             validity interval -, to the clause owner's start, the anchor and lenity dates and the
             cutoff), absolute time (years since 2000, phase in the year), missing-value masks
             (each difference carries a "missing" bit and its sign and size are zero then),
             position and value relative to the candidate, threshold pass, clause size and
             threshold, correction flags, and the referenced rule's predicted pass probability
             for an exemption clause

`representation` selects the parts (the baselines of the plan):
  frozen            semantic only (+ which item is the candidate)
  contrastive       semantic only; the projection is pretrained contrastively (train.py)
  contrastive_role  semantic + role and operator embeddings; contrastive pretraining
  tpour             semantic only; TPOUR-style temporal preference pretraining
  full              semantic + role + time (the proposed representation)
"""
import torch
from torch import nn

from sook.ctd.data import COL, NUMERIC, OPS, ROLES

CANDIDATE_ONLY = [COL["is_candidate"]]


class TemporalEncoder(nn.Module):
    def __init__(self, sem_dim, latent=256, representation="full", dropout=0.1):
        super().__init__()
        self.representation = representation
        self.use_role = representation in ("contrastive_role", "full")
        self.use_time = representation == "full"
        self.columns = list(range(len(NUMERIC))) if self.use_time else CANDIDATE_ONLY
        self.semantic = nn.Linear(sem_dim, latent)
        self.role = nn.Embedding(len(ROLES), latent, padding_idx=0)
        self.op = nn.Embedding(len(OPS), latent, padding_idx=0)
        self.time = nn.Sequential(nn.Linear(len(self.columns), latent), nn.GELU(), nn.Linear(latent, latent))
        self.fuse = nn.Sequential(nn.Linear(3 * latent, latent), nn.GELU(), nn.Dropout(dropout), nn.Linear(latent, latent))
        self.norm = nn.LayerNorm(latent)

    def forward(self, semantic, role, op, numeric):
        """semantic [..., S], role and op [...] (long), numeric [..., len(NUMERIC)] -> [..., latent]."""
        s = self.semantic(semantic)
        r = self.role(role) + self.op(op) if self.use_role else torch.zeros_like(s)
        t = self.time(numeric[..., self.columns])
        return self.norm(s + self.fuse(torch.cat([s, r, t], dim=-1)))

    def project(self, semantic):
        """The semantic projection alone (representation pretraining, probes)."""
        return self.semantic(semantic)

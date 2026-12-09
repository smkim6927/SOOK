"""Experiment configuration for the CTD neural package (JSON round trip, stable hash for run ids).

Defaults are starting points for experiments, not paper hyperparameters.
"""
from dataclasses import asdict, dataclass, field, fields
import hashlib
import json
from pathlib import Path

INTERACTIONS = ("unary", "bilinear", "mlp", "attention", "higher_order")
REPRESENTATIONS = ("frozen", "contrastive", "contrastive_role", "tpour", "full")
TRACKS = ("structured", "nl_extracted")


@dataclass
class Config:
    # data
    data: str = "data/processed/jtd-v2"
    train_split: str = "train"
    dev_split: str = "dev"
    calibration_split: str = "calibration"
    test_splits: tuple = ("test_iid", "test_ood_ops", "test_ood_depth", "test_ood_roles", "test_ood_time",
                          "test_ood_arity")
    track: str = "structured"          # structured: observable metadata; nl_extracted: an LLM's transcription
    transcriptions: str = ""           # nl_extracted: a jtd_llm run folder (its extract/<split>/predictions.jsonl)
    visibility: str = "as_known"       # as_known: records logged after the cutoff are not features; all: they are
    lang: str = "en"
    limit: int = 0                     # cases per split (0: all), for smoke runs
    # encoder
    encoder: str = "Qwen/Qwen3-Embedding-0.6B"   # "hash" for a download-free stand-in (tests, CPU smoke)
    encoder_revision: str = ""
    pooling: str = "last"
    encoder_dim: int = 1024            # output size of the encoder (hash: any)
    cache: str = "experiments/runs/ctd/cache"
    # model
    representation: str = "full"       # which item features the reasoner sees (see temporal.py)
    interaction: str = "higher_order"
    latent: int = 256
    rank: int = 32
    max_order: int = 4
    heads: int = 4
    attention_layers: int = 2
    dropout: float = 0.1
    match_parameters: bool = True      # size mlp / attention to the higher-order model's parameter count
    interaction_budget: int = 0        # > 0: size every interaction kind to about this many parameters
    # training
    seed: int = 911
    epochs: int = 20
    pretrain_epochs: int = 0           # representation objective before reasoning (contrastive / tpour)
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup: float = 0.05
    grad_clip: float = 1.0
    loss: str = "joint_ce"             # joint_ce | multi_positive
    decision_weight: float = 0.5
    evidence_weight: float = 0.2
    set_preference: float = 0.0        # weight of the SOOK set-level preference against a frozen reference
    beta: float = 0.3                  # preference sharpness (TPOUR uses 0.3)
    tpour_lambda: float = 0.5          # TPOUR-style mix: lambda * contrastive + (1 - lambda) * preference
    temperature: float = 0.05
    amp: bool = True                   # mixed precision on CUDA
    checkpoint_every: int = 200        # steps
    eval_every: int = 1                # epochs
    deterministic: bool = True
    num_threads: int = 0               # torch CPU threads (0: torch default)
    calibration_bins: int = 10
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.interaction not in INTERACTIONS:
            raise ValueError(f"interaction must be one of {INTERACTIONS}")
        if self.representation not in REPRESENTATIONS:
            raise ValueError(f"representation must be one of {REPRESENTATIONS}")
        if self.track not in TRACKS:
            raise ValueError(f"track must be one of {TRACKS}")
        if self.track == "nl_extracted" and not self.transcriptions:
            raise ValueError("track nl_extracted needs `transcriptions` (a jtd_llm run with the extract mode)")
        if self.visibility not in ("as_known", "all"):
            raise ValueError("visibility must be as_known or all")
        if self.interaction_budget < 0:
            raise ValueError("interaction_budget must be >= 0")
        self.test_splits = tuple(self.test_splits)

    def to_dict(self):
        """Every field; fields added later are left out at their default, so older run ids stay valid."""
        out = asdict(self)
        if not out["interaction_budget"]:
            del out["interaction_budget"]
        return out

    def digest(self):
        """Stable hash of every field: part of run ids and checkpoint folders."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, default=str).encode()).hexdigest()[:12]

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path, **overrides):
        values = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
        names = {f.name for f in fields(cls)}
        unknown = (set(values) | set(overrides)) - names
        if unknown:
            raise ValueError(f"unknown config fields: {sorted(unknown)}")
        return cls(**{**values, **overrides})

"""Frozen semantic encoders for record texts, with an on-disk cache.

  hash        a deterministic bag of hashed word and character n-grams (no download): tests and CPU
              smoke runs only, never a reported result
  <hub id>    a Hugging Face embedder through sook.llm.Embedder (e.g. Qwen/Qwen3-Embedding-0.6B with
              last-token pooling), frozen

The cache key of a vector is the SHA-256 of (model, revision, tokenizer, pooling, max length,
text): changing any of them can never return a stale vector. Vectors are stored as float16 in
one file per encoder setting (<cache>/<setting hash>.pt) and loaded into memory.
"""
import hashlib
from pathlib import Path
import re

import torch

WORD = re.compile(r"\w+|[^\w\s]")


class HashEncoder:
    """Unit vectors from hashed words and character trigrams (deterministic, no parameters)."""
    name, revision, tokenizer, pooling = "hash", "v1", "regex-words+char3", "sum"

    def __init__(self, dim=256):
        self.dim = dim

    def __call__(self, texts, bar=None):
        out = torch.zeros(len(texts), self.dim)
        for row, text in enumerate(texts):
            words = WORD.findall(text.lower())
            grams = words + [w[i:i + 3] for w in words for i in range(max(1, len(w) - 2))]
            for g in grams:
                h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little")
                out[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
            if bar is not None:
                bar.update(1)
        return torch.nn.functional.normalize(out, dim=-1)


class HFEncoder:
    """A frozen Hugging Face embedder (sook.llm.Embedder)."""
    def __init__(self, model, revision=None, pooling="last", device=None, max_length=512, batch_size=64):
        from sook.llm import Embedder
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.embedder = Embedder(model, revision or None, batch_size=batch_size, max_length=max_length, device=device,
                                 pooling=pooling)
        self.name, self.revision, self.pooling = model, self.embedder.commit or revision, pooling
        self.tokenizer = getattr(self.embedder.tokenizer, "name_or_path", model)
        self.max_length = max_length
        self.dim = self.embedder.model.config.hidden_size

    def __call__(self, texts, bar=None):
        return self.embedder(texts, bar=bar)


def build_encoder(config):
    if config.encoder == "hash":
        return HashEncoder(config.encoder_dim)
    return HFEncoder(config.encoder, config.encoder_revision, config.pooling)


class EmbeddingCache:
    """Text -> frozen vector, persisted per encoder setting."""

    def __init__(self, encoder, folder):
        self.encoder = encoder
        setting = "|".join(str(x) for x in (encoder.name, encoder.revision, encoder.tokenizer, encoder.pooling,
                                            getattr(encoder, "max_length", ""), getattr(encoder, "dim", "")))
        self.setting = hashlib.sha256(setting.encode()).hexdigest()[:16]
        self.path = Path(folder) / f"{self.setting}.pt"
        self.vectors = torch.load(self.path) if self.path.exists() else {}
        self.added = 0

    def key(self, text):
        return hashlib.sha256(f"{self.setting}\n{text}".encode()).hexdigest()

    def encode(self, texts, bar=None):
        """Vectors for `texts` (float32, [n, dim]); missing ones are computed and kept."""
        keys = [self.key(t) for t in texts]
        todo = sorted({k: t for k, t in zip(keys, texts) if k not in self.vectors}.items())
        if todo:
            vectors = self.encoder([t for _, t in todo], bar=bar)
            for (k, _), v in zip(todo, vectors):
                self.vectors[k] = v.to(torch.float16).cpu()
            self.added += len(todo)
        return torch.stack([self.vectors[k].float() for k in keys]) if keys else torch.zeros(0, self.encoder.dim)

    def save(self):
        if self.added:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            torch.save(self.vectors, tmp)
            tmp.replace(self.path)
            self.added = 0

"""Turn text into vectors.

``AzureEmbedder`` calls your Azure OpenAI embedding deployment. ``HashingEmbedder`` is a
deterministic, offline stand-in used by the tests (no key, no cost).
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an array of shape (len(texts), dims), one L2-normalised row per text."""
        ...


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


class AzureEmbedder:
    def __init__(self, client, deployment: str, batch_size: int = 64):
        self.client = client
        self.deployment = deployment
        self.batch_size = batch_size
        self.name = f"azure:{deployment}"

    def embed(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = self.client.embeddings.create(model=self.deployment, input=batch)
            rows.extend(item.embedding for item in sorted(resp.data, key=lambda d: d.index))
        return _normalise(np.asarray(rows, dtype=np.float32))


class HashingEmbedder:
    """Bag-of-words hashed into a fixed number of dimensions. Only for tests and demos."""

    def __init__(self, dims: int = 512):
        self.dims = dims
        self.name = f"hashing:{dims}"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dims), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"\w+", text.lower()):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                out[row, h % self.dims] += 1.0
        return _normalise(out)

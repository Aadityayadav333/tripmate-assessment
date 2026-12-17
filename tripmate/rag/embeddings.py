"""Embedding backends. All return L2-normalised float32 arrays (so inner product == cosine)."""
from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype="float32")
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class FastEmbedEmbedder:
    """Real semantic embeddings via fastembed (ONNX, no PyTorch needed)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding  # imported lazily: heavy + downloads the model once

        self.name = f"fastembed:{model_name}"
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.array(list(self._model.embed(texts))))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])


_STOP = {"a", "an", "the", "is", "are", "to", "of", "in", "for", "and", "or", "i", "do", "what", "should", "my", "me", "it", "on", "at", "can", "how"}


class HashingEmbedder:
    """Deterministic, offline bag-of-words embedder. NOT semantic — used for tests / no-network runs."""

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.name = f"hashing:{dim}"

    @staticmethod
    def _stem(tok: str) -> str:
        for suf in ("ing", "ed", "es", "s"):
            if tok.endswith(suf) and len(tok) - len(suf) >= 3:
                return tok[: -len(suf)]
        return tok

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype="float32")
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            if tok in _STOP:
                continue
            h = int(hashlib.md5(self._stem(tok).encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])


def get_embedder(backend: str, model_name: str) -> Embedder:
    if backend == "fastembed":
        return FastEmbedEmbedder(model_name)
    if backend == "hashing":
        return HashingEmbedder()
    raise ValueError(f"Unknown EMBEDDING_BACKEND '{backend}' (use 'fastembed' or 'hashing').")

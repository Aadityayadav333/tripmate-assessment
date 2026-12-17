"""Thin FAISS wrapper: build / save / load / search. Inner-product index over normalised vectors."""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from tripmate.rag.embeddings import Embedder
from tripmate.rag.models import Chunk


class VectorStore:
    def __init__(self, index: faiss.Index, chunks: list[Chunk], embedder: Embedder):
        self.index = index
        self.chunks = chunks
        self.embedder = embedder

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "VectorStore":
        vectors = embedder.embed_documents([c.text for c in chunks])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(index, chunks, embedder)

    def search(self, query: str, k: int | None = None) -> list[tuple[Chunk, float]]:
        k = min(k or len(self.chunks), len(self.chunks))
        qv = self.embedder.embed_query(query)
        scores, ids = self.index.search(qv.astype("float32"), k)
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]

    # ---- persistence -------------------------------------------------
    def save(self, directory: Path, fingerprint: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        (directory / "chunks.json").write_text(json.dumps([c.to_dict() for c in self.chunks], indent=2), encoding="utf-8")
        (directory / "meta.json").write_text(json.dumps({"fingerprint": fingerprint, "embedder": self.embedder.name}), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, embedder: Embedder, fingerprint: str) -> "VectorStore | None":
        try:
            meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
            if meta.get("fingerprint") != fingerprint or meta.get("embedder") != embedder.name:
                return None
            index = faiss.read_index(str(directory / "index.faiss"))
            chunks = [Chunk(**c) for c in json.loads((directory / "chunks.json").read_text(encoding="utf-8"))]
            return cls(index, chunks, embedder)
        except (FileNotFoundError, json.JSONDecodeError, RuntimeError, TypeError):
            return None
